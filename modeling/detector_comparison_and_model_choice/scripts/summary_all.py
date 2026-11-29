"""One table with every metric for every scored checkpoint, from the saved predictions (no GPU).

    python scripts/summary_all.py --out reports/summary_all.json --md reports/summary_all.md

Needs data/coco_freetown (scripts/convert_yolo_to_coco.py) and the prediction files reports/preds_*.json written by
the scorers of the trial folders with --save-preds (not committed because of their size; available on request).

Columns per checkpoint and zoom (z21 native, z20, z19, z18), threshold chosen on native validation as the protocol says:
  * box level ("micro": every box pooled, what the protocol reports): AP50, weighted AP50, P, R, F1;
  * tile level ("macro" over tiles): a tile counts as detected if any box clears the threshold; P, R, F1 with the
    empty-tile re-weighting, so this is the "does this tile hold a panel" view an fAIr user sees;
  * macro over zooms: mean of the per-zoom box AP50 and F1 over z21..z18, one number for "works at every zoom".
With one class, per-class macro and micro are the same number, so these two are the only macro views that exist here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_rfdetr import read_coco_gts  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402

CHECKPOINTS = [
    ("Client RF-DETR-S", "preds_client_512.json"),
    ("Baseline rerun (seed control)", "preds_rfdetr_s_512_s0_local.json"),
    ("Zoom fine-tune", "preds_zoomft_from_client_512.json"),
    ("Zoom-augmented from scratch", "preds_rfdetr_s_512_zoomaug.json"),
    ("Hard-negative fine-tune", "preds_zoomft_hardneg.json"),
    ("Hard-negative fine-tune, seed 1", "preds_zoomft_hardneg_s1.json"),
    ("RF-DETR-S online degrade, 40-ep EMA", "preds_rfdetr_s_512_online40.json"),
    ("RF-DETR-N 384 online degrade, 40-ep EMA", "preds_rfdetr_n_384_online40.json"),
    ("RF-DETR-S online degrade, corrected factors", "preds_rfdetr_s_512_online40_fix.json"),
    ("RF-DETR-N 384 online degrade, corrected factors", "preds_rfdetr_n_384_online40_fix.json"),
    ("DEIM-D-FINE-S 512", "preds_deim_dfine_s_512.json"),
    ("YOLO11s v1 seed 0, 320 px", "preds_yolo11s_s0_320.json"),
]
ZOOMS = ["z21", "z20", "z19", "z18"]


def tile_level(preds, gts, conf, neg_scale):
    tp = fp = fn = 0
    for t, g in gts.items():
        hit = any(s >= conf for _, s in preds.get(t, []))
        if g:
            tp += hit
            fn += not hit
        elif hit:
            fp += 1
    fp_w = fp * neg_scale
    p = tp / (tp + fp_w) if tp + fp_w else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f1)


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "coco_freetown")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "summary_all.json")
    ap.add_argument("--md", type=Path, default=ROOT / "reports" / "summary_all.md")
    a = ap.parse_args()
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")
    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tgm = manifest["tile_ground_m"]
    gts = {"val": read_coco_gts(a.data_dir / "valid" / "_annotations.coco.json"),
           "test": read_coco_gts(a.data_dir / "test" / "_annotations.coco.json")}
    scale = {k: manifest["splits"][k]["neg_scale"] for k in ("val", "test")}

    out, missing = {}, []
    for name, fn in CHECKPOINTS:
        path = ROOT / "reports" / fn
        if not path.exists():
            missing.append(fn)
            continue
        preds = json.loads(path.read_text(encoding="utf-8"))["preds"]
        preds = {k: {t: [(tuple(b), s) for b, s in ps] for t, ps in v.items()} for k, v in preds.items()}
        conf = best_f1_conf(preds["val_z21"], gts["val"], ev["conf_grid"], ev["iou"], scale["val"])["conf"]
        rows = {}
        for z in ZOOMS:
            r = evaluate(preds[f"test_{z}"], gts["test"], conf, tgm, ev["iou"], scale["test"])
            rows[z] = dict(ap50=r["ap50"], ap50_weighted=r["ap50_weighted"], **{k: r["at_conf"][k] for k in ("precision", "recall", "f1")},
                           recall_lt16=r["recall_by_size"]["<16px"]["recall"], fp_boxes=r["negatives"]["fp"],
                           tile=tile_level(preds[f"test_{z}"], gts["test"], conf, scale["test"]))
        macro = dict(ap50=sum(rows[z]["ap50"] for z in ZOOMS) / 4, f1=sum(rows[z]["f1"] for z in ZOOMS) / 4,
                     tile_f1=sum(rows[z]["tile"]["f1"] for z in ZOOMS) / 4)
        out[name] = dict(preds=fn, conf=conf, zooms=rows, macro_over_zooms=macro)
        print(f"{name}: conf {conf}  macro AP50 {macro['ap50']:.3f}  macro F1 {macro['f1']:.3f}  macro tile F1 {macro['tile_f1']:.3f}")

    lines = ["| Checkpoint | conf | AP50 z21 | wAP50 z21 | P | R | F1 (box) | tile P | tile R | tile F1 | AP50 z18 | F1 z18 | tile F1 z18 | macro AP50 | macro F1 | macro tile F1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, d in out.items():
        n, e, m = d["zooms"]["z21"], d["zooms"]["z18"], d["macro_over_zooms"]
        lines.append(f"| {name} | {d['conf']} | {n['ap50']:.3f} | {n['ap50_weighted']:.3f} | {n['precision']:.3f} | {n['recall']:.3f} | "
                     f"{n['f1']:.3f} | {n['tile']['precision']:.3f} | {n['tile']['recall']:.3f} | {n['tile']['f1']:.3f} | "
                     f"{e['ap50']:.3f} | {e['f1']:.3f} | {e['tile']['f1']:.3f} | {m['ap50']:.3f} | {m['f1']:.3f} | {m['tile_f1']:.3f} |")
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    a.md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
