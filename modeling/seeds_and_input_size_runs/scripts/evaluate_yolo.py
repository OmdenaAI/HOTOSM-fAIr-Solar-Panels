"""Evaluate a YOLO detector under the protocol in EVALUATION_PROTOCOL.md.

    python scripts/evaluate_yolo.py --weights runs/coco_to_freetown/weights/best.pt \
        --data-dir data/yolo_freetown --out reports/eval_coco_to_freetown.json

    # forgetting: same fixed benchmark scored for the base and the fine-tuned weights
    python scripts/evaluate_yolo.py --compare reports/eval_base.json reports/eval_tuned.json

Rules the script enforces:
  * Every image of a split is scored. A label file is looked up for each image; an empty label file is a
    negative tile. An image without a label file stops the run unless `--missing-labels negative` is given,
    a label file without an image always stops it, and the tile and box counts are checked against
    `manifest.json`, so a half-staged dataset cannot produce a report.
  * The inference size is the size the checkpoint was trained at (read from the checkpoint) unless
    `--imgsz` overrides it. The effective size and where it came from are written to the report.
  * The confidence threshold is chosen on the validation split at native zoom (shift 0) and then
    applied unchanged to the test split and to every degraded zoom. It is never tuned on test.
  * Validation is scored at every zoom as well, so model and input-size choices can be made on
    validation; the test numbers are reported once for the chosen configuration.
  * Each zoom shift s downsamples the 256 px tile by 2**s (z21 -> z20/z19/z18) and resizes it back,
    so the model sees the blur and lost detail of the coarser zoom at the same input size.
  * Empty tiles are a sample of the real ones; precision is re-weighted with manifest `neg_scale`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from solar_modeling.metrics import best_f1_conf, evaluate, forgetting  # noqa: E402

TILE = 256
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def read_gts(labels_dir: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    """Boxes per label-file stem, in tile pixels. An empty file gives an empty list."""
    gts = {}
    for f in sorted(labels_dir.glob("*.txt")):
        boxes = []
        for line in f.read_text().split("\n"):
            if line.strip():
                _, xc, yc, w, h = map(float, line.split())
                boxes.append(((xc - w / 2) * TILE, (yc - h / 2) * TILE, (xc + w / 2) * TILE, (yc + h / 2) * TILE))
        gts[f.stem] = boxes
    return gts


def list_images(images_dir: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES} if images_dir.is_dir() else {}


def read_split(data_dir: Path, split: str, manifest: dict | None = None, missing_labels: str = "error"):
    """Ground truth for every image of a split, reconciled with the label files and the manifest.

    Returns (gts keyed by image stem, image path per stem, counts). Raises SystemExit with a clear
    message when images and labels disagree or when the counts differ from manifest.json.
    """
    images = list_images(data_dir / "images" / split)
    if not images:
        raise SystemExit(f"{split}: no images in {data_dir / 'images' / split}")
    labels = read_gts(data_dir / "labels" / split)
    orphans = sorted(set(labels) - set(images))
    if orphans:
        raise SystemExit(f"{split}: {len(orphans)} label files have no image (first: {orphans[:3]}); restage the dataset")
    unlabelled = [s for s in images if s not in labels]
    if unlabelled and missing_labels != "negative":
        raise SystemExit(
            f"{split}: {len(unlabelled)} images have no label file (first: {unlabelled[:3]}). An empty label file marks a "
            "negative tile; pass --missing-labels negative to score these images as negatives, or restage the dataset.")
    gts = {s: labels.get(s, []) for s in images}
    counts = dict(images=len(images), label_files=len(labels), images_without_label=len(unlabelled),
                  positive_tiles=sum(1 for b in gts.values() if b), boxes=sum(len(b) for b in gts.values()))
    expected = (manifest or {}).get("splits", {}).get(split, {})
    if expected:
        want = dict(positive_tiles=expected.get("positives"), boxes=expected.get("boxes"))
        if expected.get("positives") is not None and expected.get("negatives") is not None:
            want["images"] = expected["positives"] + expected["negatives"]
        bad = {k: dict(found=counts[k], manifest=v) for k, v in want.items() if v is not None and counts[k] != v}
        if bad:
            raise SystemExit(f"{split}: tiles on disk do not match manifest.json: {bad}; restage the dataset")
        counts["manifest_checked"] = sorted(k for k, v in want.items() if v is not None)
    return gts, images, counts


def checkpoint_imgsz(model) -> int | None:
    """Training input size stored in an Ultralytics checkpoint, or None when it carries none."""
    ckpt = getattr(model, "ckpt", None) or {}
    size = (ckpt.get("train_args") or {}).get("imgsz")
    if isinstance(size, (list, tuple)):
        size = max(size)
    return int(size) if size else None


def resolve_imgsz(requested: int | None, trained: int | None) -> tuple[int, str]:
    if requested:
        if trained and trained != requested:
            print(f"warning: scoring at {requested} px although the checkpoint was trained at {trained} px", file=sys.stderr)
        return requested, "cli"
    if trained:
        return trained, "checkpoint"
    raise SystemExit("--imgsz is required: the checkpoint does not record the size it was trained at")


def degrade(img, shift: int):
    from PIL import Image

    if shift == 0:
        return img
    small = img.resize((TILE >> shift, TILE >> shift), Image.LANCZOS)
    return small.resize((TILE, TILE), Image.BICUBIC)


def predict(model, images_dir: Path, ids: list[str], shift: int, imgsz: int, nms_iou: float, paths: dict[str, Path] | None = None):
    from PIL import Image

    paths = paths or {}
    preds = {}
    for i in range(0, len(ids), 32):
        batch_ids = ids[i : i + 32]
        imgs = [degrade(Image.open(paths.get(t, images_dir / f"{t}.png")).convert("RGB"), shift) for t in batch_ids]
        for t, r in zip(batch_ids, model.predict(imgs, imgsz=imgsz, conf=0.001, iou=nms_iou, verbose=False)):
            preds[t] = [(tuple(b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    return preds


def run(a) -> None:
    import yaml
    from ultralytics import YOLO

    cfg = yaml.safe_load((ROOT / "configs" / "yolo11s_baseline.yaml").read_text(encoding="utf-8"))
    ev = cfg["eval"]
    if not (a.data_dir / "manifest.json").is_file():
        raise SystemExit(f"{a.data_dir} holds no manifest.json: stage the converted Freetown dataset first (see the README)")
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tile_ground_m = manifest["tile_ground_m"]
    model = YOLO(str(a.weights))
    trained_at = checkpoint_imgsz(model)
    imgsz, imgsz_source = resolve_imgsz(a.imgsz, trained_at)
    print(f"input size {imgsz} px ({imgsz_source}; checkpoint trained at {trained_at or 'unknown'})")

    sets, counts = {}, {}
    for split in ("val", "test"):
        gts, paths, counts[split] = read_split(a.data_dir, split, manifest, a.missing_labels)
        sets[split] = dict(gts=gts, paths=paths, scale=manifest["splits"][split].get("neg_scale", 1.0))
        print(f"{split}: {counts[split]['images']} tiles, {counts[split]['positive_tiles']} positive, {counts[split]['boxes']} boxes")

    val = sets["val"]
    val0 = predict(model, a.data_dir / "images" / "val", list(val["gts"]), 0, imgsz, ev["nms_iou"], val["paths"])
    chosen = best_f1_conf(val0, val["gts"], ev["conf_grid"], ev["iou"], val["scale"])
    conf = chosen["conf"]
    report = dict(weights=str(a.weights), data=str(a.data_dir), imgsz=imgsz, imgsz_source=imgsz_source, train_imgsz=trained_at,
                  missing_labels=a.missing_labels, splits=counts, conf_chosen_on_val=conf, val_at_native=chosen, val={}, test={})
    for shift in ev["zoom_shifts"]:
        z = f"z{21 - shift}"
        preds = val0 if shift == 0 else predict(model, a.data_dir / "images" / "val", list(val["gts"]), shift, imgsz, ev["nms_iou"], val["paths"])
        report["val"][z] = evaluate(preds, val["gts"], conf, tile_ground_m, ev["iou"], val["scale"])
    test = sets["test"]
    for shift in ev["zoom_shifts"]:
        z = f"z{21 - shift}"
        preds = predict(model, a.data_dir / "images" / "test", list(test["gts"]), shift, imgsz, ev["nms_iou"], test["paths"])
        report["test"][z] = evaluate(preds, test["gts"], conf, tile_ground_m, ev["iou"], test["scale"])
        r, v = report["test"][z], report["val"][z]
        print(f"{z}: val AP50 {v['ap50']:.3f} F1 {v['at_conf']['f1']:.3f} | test AP50 {r['ap50']:.3f}  P {r['at_conf']['precision']:.3f}  "
              f"R {r['at_conf']['recall']:.3f}  F1 {r['at_conf']['f1']:.3f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


def compare(a) -> None:
    before, after = (json.loads(Path(p).read_text(encoding="utf-8")) for p in a.compare)
    out = {z: forgetting(before["test"][z], after["test"][z]) for z in before["test"] if z in after["test"]}
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "eval.json")
    ap.add_argument("--imgsz", type=int, default=None,
                    help="inference size; defaults to the training size stored in the checkpoint and is required when the checkpoint has none")
    ap.add_argument("--missing-labels", choices=("error", "negative"), default="error",
                    help="what to do with an image that has no label file: stop (default) or score it as a negative tile")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE_JSON", "AFTER_JSON"))
    a = ap.parse_args()
    if a.compare:
        compare(a)
    elif a.weights and a.data_dir:
        run(a)
    else:
        ap.error("give --weights and --data-dir, or --compare")


if __name__ == "__main__":
    main()
