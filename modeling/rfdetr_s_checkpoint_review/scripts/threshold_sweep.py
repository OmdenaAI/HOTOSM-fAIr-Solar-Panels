"""Does a finer confidence grid on validation change the chosen threshold and the test F1? Uses saved predictions.

    python scripts/threshold_sweep.py --preds reports/preds_client_512.json --data-dir data/coco_freetown \
        --out reports/threshold_sweep_client_512.json

Prints the validation F1 curve (0.01 steps) and the test result at the coarse-grid choice and at the fine-grid choice.
The test split is still only read at the two thresholds chosen on validation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_rfdetr import read_coco_gts  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate, prf_at  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not a.preds.exists():
        ap.error(f"predictions not found: {a.preds} (saved by evaluate_rfdetr.py --save-preds or predict_yolo.py)")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")
    import yaml

    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    saved = json.loads(a.preds.read_text(encoding="utf-8"))["preds"]
    val_gts = read_coco_gts(a.data_dir / "valid" / "_annotations.coco.json")
    test_gts = read_coco_gts(a.data_dir / "test" / "_annotations.coco.json")
    vs, ts = manifest["splits"]["val"]["neg_scale"], manifest["splits"]["test"]["neg_scale"]

    def to_tuples(p):
        return {t: [(tuple(b), s) for b, s in ps] for t, ps in p.items()}

    val, test = to_tuples(saved["val_z21"]), to_tuples(saved["test_z21"])
    coarse = best_f1_conf(val, val_gts, ev["conf_grid"], ev["iou"], vs)
    fine_grid = [i / 100 for i in range(5, 96)]
    curve = [prf_at(val, val_gts, c, ev["iou"], vs) for c in fine_grid]
    fine = max(curve, key=lambda d: d["f1"])
    out = dict(coarse_choice=coarse, fine_choice=fine, val_curve=curve, test={})
    for name, c in (("coarse", coarse["conf"]), ("fine", fine["conf"])):
        r = evaluate(test, test_gts, c, manifest["tile_ground_m"], ev["iou"], ts)
        out["test"][name] = r
        print(f"{name} grid: conf {c:.2f}  val F1 {out[name + '_choice']['f1']:.3f}  ->  test F1 {r['at_conf']['f1']:.3f}  "
              f"P {r['at_conf']['precision']:.3f}  R {r['at_conf']['recall']:.3f}  R<16 {r['recall_by_size']['<16px']['recall']:.2f}  "
              f"FP/km2 {r['negatives']['fp_per_km2']:.1f}")
    flat = sorted(curve, key=lambda d: -d["f1"])[:8]
    print("val F1 top:", ", ".join(f"{d['conf']:.2f}:{d['f1']:.3f}" for d in flat))
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
