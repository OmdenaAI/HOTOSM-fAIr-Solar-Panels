"""Evaluate an RF-DETR checkpoint under the protocol in EVALUATION_PROTOCOL.md (same scorer as YOLO and EfficientNet).

    python scripts/evaluate_rfdetr.py --weights weights/rfdetr_s_512_s0_client.pth \
        --data-dir data/coco_freetown --out reports/eval_client_512.json --save-preds reports/preds_client_512.json

Rules enforced (identical to scripts/evaluate_yolo.py of the YOLO11s trials):
  * the tile, positive-tile and box counts of each split are checked against manifest.json and the image files on
    disk before anything is scored (a split that does not match stops the run; the counts go into the report);
  * confidence threshold chosen on the validation split at native zoom, then applied unchanged to test and to
    every degraded zoom (z20, z19, z18 = tile downsampled by 2, 4, 8 and resized back to 256 px);
  * validation is scored at every zoom like test (the `val` block), so model and recipe choices can be made on
    validation; the test block is reported once;
  * empty tiles are a sample of the real ones, precision uses the manifest `neg_scale`;
  * predictions are kept down to confidence 0.001 for AP50; only class 0 (solar_panel) is kept, RF-DETR's
    top-300 selection also returns copies labelled with the background slot.
Extra fields against the YOLO reports: `ap50_weighted` (empty-tile false positives weighted like F1), `shape`
(inference size), `ms_per_tile`, and `preds_per_tile` above the chosen confidence.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402

TILE = 256
SPLIT_DIRS = {"val": "valid", "test": "test"}


def read_coco_gts(ann_file: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    by_id = {im["id"]: Path(im["file_name"]).stem for im in coco["images"]}
    gts: dict[str, list] = {stem: [] for stem in by_id.values()}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gts[by_id[a["image_id"]]].append((x, y, x + w, y + h))
    return gts


def check_splits(data_dir: Path, manifest: dict, gts_by_split: dict[str, dict]) -> dict:
    """Stop unless every scored split matches manifest.json and the image files on disk; return the counts."""
    out = {}
    for split, gts in gts_by_split.items():
        folder = data_dir / SPLIT_DIRS[split]
        on_disk = {p.stem for p in folder.glob("*.png")}
        listed = set(gts)
        if on_disk != listed:
            missing, extra = sorted(listed - on_disk)[:5], sorted(on_disk - listed)[:5]
            raise SystemExit(f"{split}: the images in {folder} do not match _annotations.coco.json "
                             f"(listed but no file: {missing}; file but not listed: {extra}); rebuild the split")
        m = manifest["splits"][split]
        counts = dict(tiles=len(gts), positive_tiles=sum(1 for g in gts.values() if g), boxes=sum(len(g) for g in gts.values()))
        expected = dict(tiles=m["positives"] + m["negatives"], positive_tiles=m["positives"], boxes=m["boxes"])
        if counts != expected:
            raise SystemExit(f"{split}: counts {counts} differ from manifest.json {expected}; rebuild the split")
        out[split] = dict(counts, neg_scale=m.get("neg_scale", 1.0), checked_against="manifest.json and the image files")
    return out


def degrade(img, shift: int):
    from PIL import Image

    if shift == 0:
        return img
    small = img.resize((TILE >> shift, TILE >> shift), Image.LANCZOS)
    return small.resize((TILE, TILE), Image.BICUBIC)


def load_model(weights: Path, device: str, model: str = "small"):
    import torch
    from rfdetr import RFDETRNano, RFDETRSmall

    # The checkpoint names its class; a Nano file loaded as Small would still load (strict=False) with an untrained
    # decoder layer and the wrong input size, so the two must agree.
    cls = {"small": RFDETRSmall, "nano": RFDETRNano}[model]
    saved = torch.load(str(weights), map_location="cpu", weights_only=False).get("model_name")
    if saved and saved != cls.__name__:
        raise SystemExit(f"{weights} is a {saved} checkpoint; pass --model {'nano' if saved == 'RFDETRNano' else 'small'}")
    # num_classes is left unset so the head size is taken from the checkpoint (1 class + background slot); the path is
    # resolved because rfdetr sends a bare file name to its own cache folder
    return cls(pretrain_weights=str(weights.resolve()), device=device)


def predict(model, images_dir: Path, ids: list[str], shift: int, shape: int, batch: int, floor: float,
            antialias: bool) -> tuple[dict, float]:
    from PIL import Image

    preds, seconds = {}, 0.0
    for i in range(0, len(ids), batch):
        batch_ids = ids[i : i + batch]
        imgs = [degrade(Image.open(images_dir / f"{t}.png").convert("RGB"), shift) for t in batch_ids]
        t0 = time.perf_counter()
        dets = model.predict(imgs, threshold=floor, shape=(shape, shape), include_source_image=False, antialias=antialias)
        seconds += time.perf_counter() - t0
        if not isinstance(dets, list):
            dets = [dets]
        for t, d in zip(batch_ids, dets):
            keep = d.class_id == 0 if d.class_id is not None else slice(None)
            preds[t] = [(tuple(map(float, b)), float(c)) for b, c in zip(d.xyxy[keep].tolist(), d.confidence[keep].tolist())]
    return preds, 1000 * seconds / max(len(ids), 1)


def score_split(predict_fn, images_dir: Path, gts: dict, scale: float, conf: float, ev: dict, tile_ground_m: float,
                shifts, saved: dict | None = None, prefix: str = "test", quiet: bool = False) -> dict:
    """Score one split at the given zoom shifts with a fixed confidence; predict_fn(images_dir, ids, shift) -> (preds, ms)."""
    out = {}
    ids = list(gts)
    for shift in shifts:
        preds, ms = predict_fn(images_dir, ids, shift)
        if saved is not None:
            saved[f"{prefix}_z{21 - shift}"] = preds
        r = evaluate(preds, gts, conf, tile_ground_m, ev["iou"], scale)
        r["ms_per_tile"] = ms
        r["preds_per_tile"] = sum(1 for ps in preds.values() for _, s in ps if s >= conf) / len(ids)
        out[f"z{21 - shift}"] = r
        if not quiet:
            print(f"{prefix} z{21 - shift}: AP50 {r['ap50']:.3f} (weighted {r['ap50_weighted']:.3f})  P {r['at_conf']['precision']:.3f}  "
                  f"R {r['at_conf']['recall']:.3f}  F1 {r['at_conf']['f1']:.3f}  R<16 {r['recall_by_size']['<16px']['recall']:.2f}  "
                  f"FP/km2 {r['negatives']['fp_per_km2']:.1f}  {ms:.1f} ms/tile")
    return out


def load_sets(data_dir: Path) -> tuple[dict, dict, float]:
    """Manifest, the ground truth of the validation and test splits (checked) and the tile ground size."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    sets = {}
    for split, d in SPLIT_DIRS.items():
        gts = read_coco_gts(data_dir / d / "_annotations.coco.json")
        sets[split] = dict(gts=gts, scale=manifest["splits"][split].get("neg_scale", 1.0))
    splits = check_splits(data_dir, manifest, {s: v["gts"] for s, v in sets.items()})
    return manifest, dict(sets, splits=splits), manifest["tile_ground_m"]


def run(a) -> None:
    import yaml

    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest, sets, tile_ground_m = load_sets(a.data_dir)
    if a.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA device available; pass --device cpu (slower, same numbers)")
    model = load_model(a.weights, a.device, a.model)
    shape = a.shape or model.model_config.resolution
    floor = ev["pred_conf_floor"]

    def pf(images_dir, ids, shift):
        return predict(model, images_dir, ids, shift, shape, a.batch, floor, a.antialias)

    saved = {}
    val0, _ = pf(a.data_dir / "valid", list(sets["val"]["gts"]), 0)
    chosen = best_f1_conf(val0, sets["val"]["gts"], ev["conf_grid"], ev["iou"], sets["val"]["scale"])
    conf = chosen["conf"]
    val_full = evaluate(val0, sets["val"]["gts"], conf, tile_ground_m, ev["iou"], sets["val"]["scale"])
    report = dict(weights=str(a.weights), data=str(a.data_dir), model=f"RF-DETR-{a.model[0].upper()}", shape=shape, antialias=a.antialias,
                  splits=sets["splits"], conf_chosen_on_val=conf, val_at_native=chosen, val_ap50=val_full["ap50"],
                  val_ap50_weighted=val_full["ap50_weighted"], val={}, test={})
    print(f"val z21: AP50 {val_full['ap50']:.3f} (weighted {val_full['ap50_weighted']:.3f})  conf {conf}  F1 {chosen['f1']:.3f}")
    # validation at every zoom (choices are made here), then the test split once
    report["val"] = score_split(pf, a.data_dir / "valid", sets["val"]["gts"], sets["val"]["scale"], conf, ev, tile_ground_m,
                                ev["zoom_shifts"], saved, prefix="val")
    report["test"] = score_split(pf, a.data_dir / "test", sets["test"]["gts"], sets["test"]["scale"], conf, ev, tile_ground_m,
                                 ev["zoom_shifts"], saved, prefix="test")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if a.save_preds:
        a.save_preds.write_text(json.dumps(dict(shape=shape, conf_floor=floor, preds=saved)), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="COCO layout from scripts/convert_yolo_to_coco.py")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "eval_rfdetr.json")
    ap.add_argument("--save-preds", type=Path, default=None, help="also save raw predictions (val and test, z21..z18)")
    ap.add_argument("--shape", type=int, default=None, help="inference size; default = the checkpoint's resolution")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    ap.add_argument("--antialias", action="store_true", help="antialiased resize to the model input (see rfdetr predict docs)")
    ap.add_argument("--model", choices=["small", "nano"], default="small", help="RF-DETR size the checkpoint belongs to")
    a = ap.parse_args()
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")
    run(a)


if __name__ == "__main__":
    main()
