"""Train YOLO11s (Ultralytics) for solar-panel detection.

    python scripts/train_yolo.py --regime base --data data/yolo_freetown/dataset.yaml --name coco_to_freetown
    python scripts/train_yolo.py --regime finetune --weights runs/coco_to_freetown/weights/best.pt \
        --data data/adapt_kakuma/dataset.yaml --name base_to_kakuma

Regimes come from configs/yolo11s_baseline.yaml. `--set key=value` overrides any training key.
The COCO baseline for the acceptance bar is the same command with `--weights yolo11s.pt`
on the same adaptation data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "yolo11s_baseline.yaml")
    ap.add_argument("--regime", choices=["base", "finetune"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", default=None, help="starting weights; default from the config (COCO yolo11s.pt)")
    ap.add_argument("--imgsz", type=int, default=None, help="training image size; default from the config (640)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", type=Path, default=ROOT / "runs")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics is not installed. See requirements.txt (install a CUDA build of torch first).")

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    args = dict(cfg["train_base" if a.regime == "base" else "train_finetune"])
    for kv in a.set:
        k, v = kv.split("=", 1)
        args[k] = yaml.safe_load(v)
    if not a.data.is_file():
        raise SystemExit(f"{a.data} not found: stage the dataset first (see the README)")
    model = YOLO(a.weights or cfg["model"]["weights"])
    model.train(
        data=str(a.data), imgsz=a.imgsz or cfg["model"]["imgsz"], single_cls=cfg["model"]["single_cls"],
        project=str(a.project), name=a.name, exist_ok=False, **args,
    )


if __name__ == "__main__":
    main()
