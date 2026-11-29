"""Save raw YOLO predictions (conf >= 0.001) in the same JSON layout as scripts/evaluate_rfdetr.py --save-preds.

    python scripts/predict_yolo.py --weights weights/yolo11s_coco_seed0_320_best.pt \
        --data-dir data/coco_freetown --imgsz 320 --out reports/preds_yolo11s_s0_320.json

Used by scripts/score_analysis.py to compare how the two detector families score the same small panels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_rfdetr import SPLIT_DIRS, degrade, read_coco_gts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--nms-iou", type=float, default=0.45)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")

    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    saved = {}
    jobs = [("val", 0)] + [("test", s) for s in (0, 1, 2, 3)]
    for split, shift in jobs:
        d = a.data_dir / SPLIT_DIRS[split]
        ids = list(read_coco_gts(d / "_annotations.coco.json"))
        preds = {}
        for i in range(0, len(ids), 32):
            batch_ids = ids[i : i + 32]
            imgs = [degrade(Image.open(d / f"{t}.png").convert("RGB"), shift) for t in batch_ids]
            for t, r in zip(batch_ids, model.predict(imgs, imgsz=a.imgsz, conf=0.001, iou=a.nms_iou, device=a.device, verbose=False)):
                preds[t] = [(tuple(b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        saved[f"{split}_z{21 - shift}"] = preds
        print(split, f"z{21 - shift}", len(preds), "tiles")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(shape=a.imgsz, conf_floor=0.001, preds=saved)), encoding="utf-8")


if __name__ == "__main__":
    main()
