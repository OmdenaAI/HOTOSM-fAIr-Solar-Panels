"""Re-score a trained EfficientNet detector with a wider confidence grid.

    python scripts/effnet_rescore.py --name effnet_b3_frcnn

`effnet_detector.py` picks the confidence on validation from 0.05 to 0.70. The Faster R-CNN scores are high, and the
chosen value was the top of that grid, so this script extends the grid to 0.98 and re-scores the saved best.pt. The
threshold is still chosen on validation only; test is scored once at that threshold. Writes reports/eval_<name>_widegrid.json.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from effnet_detector import build_model, predict, read_gts  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402

GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="effnet_b3_frcnn")
    ap.add_argument("--backbone", default="b3")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "yolo_freetown")
    ap.add_argument("--imgsz", type=int, default=320)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    ground = manifest["tile_ground_m"]
    model = build_model(a.backbone, a.imgsz, pretrained=False).to(device)
    ckpt = ROOT / "runs" / a.name / "best.pt"
    if not ckpt.exists():  # delivery folder keeps the checkpoint under weights/
        ckpt = ROOT / "weights" / f"{a.name}_best.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))

    val_gts = read_gts(a.data_dir / "labels" / "val")
    val_preds = predict(model, a.data_dir / "images" / "val", sorted(val_gts), 0, device)
    chosen = best_f1_conf(val_preds, val_gts, GRID, 0.5, manifest["splits"]["val"]["neg_scale"])
    conf = chosen["conf"]
    test_gts = read_gts(a.data_dir / "labels" / "test")
    report = dict(conf_chosen_on_val=conf, val_at_native=chosen, grid=GRID, test={})
    for shift in (0, 1, 2, 3):
        preds = predict(model, a.data_dir / "images" / "test", sorted(test_gts), shift, device)
        r = report["test"][f"z{21 - shift}"] = evaluate(preds, test_gts, conf, ground, 0.5, manifest["splits"]["test"]["neg_scale"])
        print(f"conf {conf}  z{21 - shift}: AP50 {r['ap50']:.3f}  P {r['at_conf']['precision']:.3f}  R {r['at_conf']['recall']:.3f}  F1 {r['at_conf']['f1']:.3f}", flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"eval_{a.name}_widegrid.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
