"""Score a detector on one Kakuma adaptation split (validation and test, native 256 px tiles).

    python scripts/evaluate_kakuma.py --weights runs/kakuma_gradual_s0_p3/weights/best.pt \
        --data-dir data/kakuma_adapt/s0 --out reports/eval_gradual_kakuma_s0.json

Same rules as `evaluate_yolo.py`: every image is scored, counts are checked against manifest.json, the input size comes from the checkpoint,
the confidence is chosen on the validation split and the test split is scored once. The tiles are used as staged (empty tiles are not
re-weighted), so precision and F1 depend on that empty-tile share and compare runs only within this benchmark. The false-boxes-per-km2 field rests on a few thousand square metres of empty tiles and is not meaningful.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_yolo import checkpoint_imgsz, predict, read_split, resolve_imgsz  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402

GSD_M = 0.0497  # metres per pixel of the Kakuma chips; only used for the false-boxes-per-km2 field


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=None, help="defaults to the training size stored in the checkpoint")
    a = ap.parse_args()
    import yaml
    from ultralytics import YOLO

    ev = yaml.safe_load((ROOT / "configs" / "yolo11s_baseline.yaml").read_text(encoding="utf-8"))["eval"]
    if not (a.data_dir / "manifest.json").is_file():
        raise SystemExit(f"{a.data_dir} holds no manifest.json: build the adaptation sets first (see the README)")
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    model = YOLO(str(a.weights))
    trained = checkpoint_imgsz(model)
    imgsz, source = resolve_imgsz(a.imgsz, trained)
    sets, counts = {}, {}
    for split in ("val", "test"):
        gts, paths, counts[split] = read_split(a.data_dir, split, manifest)
        sets[split] = dict(gts=gts, preds=predict(model, a.data_dir / "images" / split, list(gts), 0, imgsz, ev["nms_iou"], paths))
    chosen = best_f1_conf(sets["val"]["preds"], sets["val"]["gts"], ev["conf_grid"], ev["iou"])
    ground_m = 256 * GSD_M
    report = dict(weights=str(a.weights), data=str(a.data_dir), imgsz=imgsz, imgsz_source=source, train_imgsz=trained, splits=counts,
                  conf_chosen_on_val=chosen["conf"],
                  val=evaluate(sets["val"]["preds"], sets["val"]["gts"], chosen["conf"], ground_m, ev["iou"]),
                  test=evaluate(sets["test"]["preds"], sets["test"]["gts"], chosen["conf"], ground_m, ev["iou"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    t = report["test"]
    print(f"conf {chosen['conf']}: test AP50 {t['ap50']:.3f}  P {t['at_conf']['precision']:.3f}  R {t['at_conf']['recall']:.3f}  F1 {t['at_conf']['f1']:.3f}")


if __name__ == "__main__":
    main()
