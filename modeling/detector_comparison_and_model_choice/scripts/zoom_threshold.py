"""Zoom-aware threshold check: choose the confidence threshold on degraded validation tiles instead of native-zoom validation only.

    python scripts/zoom_threshold.py --weights runs/zoomft_from_client/checkpoint_best_total.pth \
        --test-preds reports/preds_zoomft_from_client_512.json --out reports/zoom_threshold_zoomft.json

The protocol picks one threshold on native validation and applies it to every zoom, so at z18 the threshold has
never seen a coarse false positive. Here validation is degraded the same way as test (z20, z19, z18) and three
rules are compared on the saved test predictions:
  * native  : the protocol's rule (threshold from native validation), the reference;
  * per-zoom: one threshold per zoom, chosen on validation degraded to that zoom (needs the zoom at inference time;
              fAIr knows it);
  * pooled  : one threshold chosen on the union of native and degraded validation tiles (one threshold for all zooms).
Only the threshold changes; the model and its ranking (AP50) do not.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_rfdetr import load_model, predict, read_coco_gts  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--test-preds", type=Path, required=True, help="preds JSON saved by evaluate_rfdetr.py --save-preds")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "coco_freetown")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grid-max", type=float, default=0.9,
                    help="per-zoom and pooled choices may also use 0.75, 0.8, ... up to this value: the degraded-zoom "
                         "optimum sits at the protocol grid's ceiling (0.7). The native choice stays on the protocol grid")
    a = ap.parse_args()
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    if not a.test_preds.exists():
        ap.error(f"prediction file not found: {a.test_preds} (saved by evaluate_rfdetr.py --save-preds)")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")

    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    grid = [round(x, 2) for x in ev["conf_grid"]]  # the protocol grid: the native (reference) choice stays on it
    grid_ext = sorted(set(grid) | {round(0.05 * k, 2) for k in range(1, 20) if max(grid) < 0.05 * k <= a.grid_max + 1e-9})
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tgm = manifest["tile_ground_m"]
    val_gts = read_coco_gts(a.data_dir / "valid" / "_annotations.coco.json")
    test_gts = read_coco_gts(a.data_dir / "test" / "_annotations.coco.json")
    val_scale, test_scale = manifest["splits"]["val"]["neg_scale"], manifest["splits"]["test"]["neg_scale"]
    saved = json.loads(a.test_preds.read_text(encoding="utf-8"))
    shape = saved["shape"]
    test_preds = {k: {t: [(tuple(b), s) for b, s in ps] for t, ps in v.items()}
                  for k, v in saved["preds"].items() if k.startswith("test_")}

    model = load_model(a.weights, "cuda")
    val_preds = {}
    for shift in ev["zoom_shifts"]:
        val_preds[shift], _ = predict(model, a.data_dir / "valid", list(val_gts), shift, shape, a.batch,
                                      ev["pred_conf_floor"], False)

    native = best_f1_conf(val_preds[0], val_gts, grid, ev["iou"], val_scale)["conf"]
    pooled_preds = {f"{t}@z{21 - s}": ps for s, vp in val_preds.items() for t, ps in vp.items()}
    pooled_gts = {f"{t}@z{21 - s}": val_gts[t] for s in val_preds for t in val_gts}
    pooled = best_f1_conf(pooled_preds, pooled_gts, grid_ext, ev["iou"], val_scale)["conf"]

    report = dict(weights=str(a.weights), shape=shape, grid=grid, grid_extended=grid_ext, conf_native=native, conf_pooled=pooled, zooms={})
    print(f"{a.weights.parent.name}/{a.weights.name}: native conf {native}  pooled conf {pooled}")
    for shift in ev["zoom_shifts"]:
        z = f"z{21 - shift}"
        per_zoom = best_f1_conf(val_preds[shift], val_gts, grid_ext, ev["iou"], val_scale)["conf"]
        row = dict(conf_per_zoom=per_zoom)
        for rule, conf in (("native", native), ("per_zoom", per_zoom), ("pooled", pooled)):
            r = evaluate(test_preds[f"test_{z}"], test_gts, conf, tgm, ev["iou"], test_scale)
            row[rule] = dict(conf=conf, precision=r["at_conf"]["precision"], recall=r["at_conf"]["recall"],
                             f1=r["at_conf"]["f1"], recall_lt16=r["recall_by_size"]["<16px"]["recall"],
                             fp_boxes=r["negatives"]["fp"], fp_per_km2=r["negatives"]["fp_per_km2"])
            print(f"  {z} {rule:9s} conf {conf:.2f}  P {row[rule]['precision']:.3f}  R {row[rule]['recall']:.3f}  "
                  f"F1 {row[rule]['f1']:.3f}  R<16 {row[rule]['recall_lt16']:.2f}  FP boxes {row[rule]['fp_boxes']}")
        report["zooms"][z] = row
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
