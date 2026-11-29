"""Add the validation-at-every-zoom block (`val`) and the split-count check (`splits`) to an existing evaluation report.

    python scripts/validation_by_zoom.py --report reports/eval_zoomft_hardneg.json --weights runs/zoomft_hardneg/checkpoint_best_total.pth --data-dir data/coco_freetown
    python scripts/validation_by_zoom.py --framework deim --report reports/eval_deim_dfine_s_512.json --weights deim/runs/deim_dfine_s_512/best_stg2.pth --config deim/configs/deim_dfine_s_512_freetown_16ep.yml --data-dir data/coco_freetown

The report's own confidence (chosen on native-zoom validation) and inference size are reused, the validation split is
scored at z21, z20, z19 and z18 exactly like the test split, and the report is rewritten in place with the two new
blocks; the test block is not touched. Newer reports written by evaluate_rfdetr.py / evaluate_deim.py already carry
both blocks; this script brings older reports up to the same layout. Never run it beside a training job on a 6 GB GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_rfdetr import load_model, load_sets, predict, score_split  # noqa: E402


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True, help="evaluation report to extend in place")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="COCO layout from scripts/convert_yolo_to_coco.py")
    ap.add_argument("--framework", choices=["rfdetr", "deim"], default="rfdetr")
    ap.add_argument("--model", choices=["small", "nano"], default=None, help="RF-DETR size; default = the report's")
    ap.add_argument("--config", type=Path, default=None, help="DEIM training yaml (deim only)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not a.report.exists():
        ap.error(f"report not found: {a.report}")
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")
    if a.framework == "deim" and not (a.config and a.config.exists()):
        ap.error("--config (the DEIM training yaml) is required with --framework deim")

    report = json.loads(a.report.read_text(encoding="utf-8"))
    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest, sets, tile_ground_m = load_sets(a.data_dir)
    conf, shape, floor = report["conf_chosen_on_val"], report["shape"], ev["pred_conf_floor"]

    if a.framework == "rfdetr":
        model_size = a.model or {"RF-DETR-S": "small", "RF-DETR-N": "nano"}[report["model"]]
        model = load_model(a.weights, a.device, model_size)
        antialias = bool(report.get("antialias", False))

        def pf(images_dir, ids, shift):
            return predict(model, images_dir, ids, shift, shape, a.batch, floor, antialias)
    else:
        from evaluate_deim import DeimDetector
        from evaluate_deim import predict as predict_deim

        model = DeimDetector(a.config, a.weights, a.device)

        def pf(images_dir, ids, shift):
            return predict_deim(model, images_dir, ids, shift, shape, a.batch, floor)

    print(f"{a.report.name}: conf {conf}, shape {shape}")
    val = score_split(pf, a.data_dir / "valid", sets["val"]["gts"], sets["val"]["scale"], conf, ev, tile_ground_m,
                      ev["zoom_shifts"], prefix="val")
    native = report.get("val_at_native", {}).get("f1")
    if native is not None and abs(val["z21"]["at_conf"]["f1"] - native) > 0.01:
        print(f"warning: native validation F1 {val['z21']['at_conf']['f1']:.3f} differs from the report's {native:.3f}")
    new = {}
    for k, v in report.items():
        new[k] = v
        if k == "val_ap50_weighted":
            new["splits"] = sets["splits"]
            new["val"] = val
    new.setdefault("splits", sets["splits"])
    new.setdefault("val", val)
    a.report.write_text(json.dumps(new, indent=2), encoding="utf-8")
    print(f"written {a.report}")


if __name__ == "__main__":
    main()
