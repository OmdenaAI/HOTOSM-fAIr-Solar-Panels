"""Evaluate a YOLO detector under the protocol in EVALUATION_PROTOCOL.md.

    python scripts/evaluate_yolo.py --weights runs/coco_to_freetown/weights/best.pt \
        --data-dir data/yolo_freetown --out reports/eval_coco_to_freetown.json

    # forgetting: same fixed benchmark scored for the base and the fine-tuned weights
    python scripts/evaluate_yolo.py --compare reports/eval_base.json reports/eval_tuned.json

Rules the script enforces:
  * The confidence threshold is chosen on the validation split at native zoom (shift 0) and then
    applied unchanged to the test split and to every degraded zoom. It is never tuned on test.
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


def read_gts(labels_dir: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    gts = {}
    for f in sorted(labels_dir.glob("*.txt")):
        boxes = []
        for line in f.read_text().split("\n"):
            if line.strip():
                _, xc, yc, w, h = map(float, line.split())
                boxes.append(((xc - w / 2) * TILE, (yc - h / 2) * TILE, (xc + w / 2) * TILE, (yc + h / 2) * TILE))
        gts[f.stem] = boxes
    return gts


def degrade(img, shift: int):
    from PIL import Image

    if shift == 0:
        return img
    small = img.resize((TILE >> shift, TILE >> shift), Image.LANCZOS)
    return small.resize((TILE, TILE), Image.BICUBIC)


def predict(model, images_dir: Path, ids: list[str], shift: int, imgsz: int, nms_iou: float):
    from PIL import Image

    preds = {}
    for i in range(0, len(ids), 32):
        batch_ids = ids[i : i + 32]
        imgs = [degrade(Image.open(images_dir / f"{t}.png").convert("RGB"), shift) for t in batch_ids]
        for t, r in zip(batch_ids, model.predict(imgs, imgsz=imgsz, conf=0.001, iou=nms_iou, verbose=False)):
            preds[t] = [(tuple(b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    return preds


def run(a) -> None:
    import yaml
    from ultralytics import YOLO

    cfg = yaml.safe_load((ROOT / "configs" / "yolo11s_baseline.yaml").read_text(encoding="utf-8"))
    ev = cfg["eval"]
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tile_ground_m = manifest["tile_ground_m"]
    model = YOLO(str(a.weights))
    imgsz = a.imgsz or cfg["model"]["imgsz"]

    sets = {}
    for split in ("val", "test"):
        gts = read_gts(a.data_dir / "labels" / split)
        sets[split] = dict(gts=gts, scale=manifest["splits"][split].get("neg_scale", 1.0))

    val0 = predict(model, a.data_dir / "images" / "val", list(sets["val"]["gts"]), 0, imgsz, ev["nms_iou"])
    chosen = best_f1_conf(val0, sets["val"]["gts"], ev["conf_grid"], ev["iou"], sets["val"]["scale"])
    conf = chosen["conf"]
    report = dict(weights=str(a.weights), data=str(a.data_dir), conf_chosen_on_val=conf, val_at_native=chosen, test={})
    for shift in ev["zoom_shifts"]:
        preds = predict(model, a.data_dir / "images" / "test", list(sets["test"]["gts"]), shift, imgsz, ev["nms_iou"])
        report["test"][f"z{21 - shift}"] = evaluate(preds, sets["test"]["gts"], conf, tile_ground_m, ev["iou"], sets["test"]["scale"])
        r = report["test"][f"z{21 - shift}"]
        print(f"z{21 - shift}: AP50 {r['ap50']:.3f}  P {r['at_conf']['precision']:.3f}  R {r['at_conf']['recall']:.3f}  F1 {r['at_conf']['f1']:.3f}")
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
    ap.add_argument("--imgsz", type=int, default=None, help="inference size; use the size the model was trained at (default from the config, 640)")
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
