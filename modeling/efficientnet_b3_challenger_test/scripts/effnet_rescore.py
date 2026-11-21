"""Score a trained EfficientNet detector on the validation and test splits at every zoom, with a chosen confidence grid.

    python scripts/effnet_rescore.py --weights weights/effnet_b3_frcnn_best.pt --grid wide       # reports/eval_effnet_b3_frcnn_widegrid.json
    python scripts/effnet_rescore.py --weights weights/effnet_b3_frcnn_best.pt --grid original   # reports/eval_effnet_b3_frcnn.json

The first training run chose its confidence on a grid that stopped at 0.70. The Faster R-CNN scores are high and the
chosen value was the top of that grid, so the `wide` grid extends it to 0.98. Both reports are produced here from the same
checkpoint with the same scoring code (`score_checkpoint` in effnet_detector.py): the confidence is chosen on validation
only and the test split is read at that confidence. Nothing is retrained.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "effnet_b3_frcnn_best.pt")
    ap.add_argument("--grid", choices=("wide", "original"), default="wide")
    ap.add_argument("--backbone", default="b3")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "yolo_freetown")
    ap.add_argument("--imgsz", type=int, default=320, help="the size the checkpoint was trained at")
    ap.add_argument("--name", default="effnet_b3_frcnn")
    ap.add_argument("--out", type=Path, default=None, help="default reports/eval_<name>[_widegrid].json")
    ap.add_argument("--missing-labels", choices=("error", "negative"), default="error")
    ap.add_argument("--train-seed", type=int, default=0, help="seed of the training run that made the checkpoint (recorded in the report)")
    a = ap.parse_args()
    if not a.weights.is_file():
        raise SystemExit(f"{a.weights} not found: train with scripts/effnet_detector.py or place the checkpoint there (see the README)")
    import torch
    from effnet_detector import CONF_GRID, ORIGINAL_GRID, load_checkpoint, load_manifest, score_checkpoint

    load_manifest(a.data_dir)  # clear message before loading the model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = CONF_GRID if a.grid == "wide" else ORIGINAL_GRID
    model = load_checkpoint(a.weights, a.backbone, a.imgsz, device)
    report = score_checkpoint(model, a.data_dir, a.imgsz, device, grid, weights=a.weights.name, missing_labels=a.missing_labels)
    report["train_seed"] = a.train_seed
    out = a.out or ROOT / "reports" / (f"eval_{a.name}_widegrid.json" if a.grid == "wide" else f"eval_{a.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"conf chosen on validation: {report['conf_chosen_on_val']}  -> {out}")


if __name__ == "__main__":
    main()
