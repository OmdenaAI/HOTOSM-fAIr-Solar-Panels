"""Score saved detections (scripts/run_external_inference.py) against the ground truth of every dataset.

Metrics come from the team's framework-independent `solar_modeling.metrics`; this file adds the ones that
do not depend on how objects are split into boxes (area-based F1) and recall by physical size.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar_modeling import metrics as M  # noqa: E402


def load(eval_dir: Path, models: list[str]):
    gt = json.loads((eval_dir / "gt.json").read_text(encoding="utf-8"))
    pred = {m: json.loads((eval_dir / f"preds_{m}.json").read_text(encoding="utf-8")) for m in models}
    return gt, pred


def tile_data(gt, pred, ds, model):
    gts, preds = {}, {}
    for t, d in gt[ds]["tiles"].items():
        gts[t] = [tuple(b) for b in d["boxes"]]
        preds[t] = [((p[0], p[1], p[2], p[3]), p[4]) for p in pred[model][ds].get(t, [])]
    return gts, preds


def area_f1(gt, pred, ds, model, conf):
    """Overlap of the union of predicted boxes with the labelled area; ignores how objects are split."""
    tp = fp = fn = 0
    for t, d in gt[ds]["tiles"].items():
        gm = np.zeros((d["h"], d["w"]), np.uint8)
        pm = np.zeros_like(gm)
        for poly in d["polys"]:
            cv2.fillPoly(gm, [np.round(np.array(poly)).astype(np.int32)], 1)
        for p in pred[model][ds].get(t, []):
            if p[4] >= conf:
                cv2.rectangle(pm, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), 1, -1)
        tp += int((gm & pm).sum())
        fp += int((pm & ~gm.astype(bool)).sum())
        fn += int((gm & ~pm.astype(bool)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(p=p, r=r, f1=2 * p * r / (p + r) if p + r else 0.0)


def recall_small_large(gt, ds, gts, preds, conf, small_m2):
    kept = {t: [q for q in ps if q[1] >= conf] for t, ps in preds.items()}
    _, matched = M.collect(kept, {t: g for t, g in gts.items() if g}, 0.5)
    gsd = gt[ds]["gsd_m"]
    n = {"small": 0, "large": 0}
    hit = dict(n)
    for t, g in gts.items():
        for j, b in enumerate(g):
            k = "small" if (b[2] - b[0]) * (b[3] - b[1]) * gsd ** 2 < small_m2 else "large"
            n[k] += 1
            hit[k] += j in matched.get(t, set())
    return {k: (hit[k] / n[k] if n[k] else float("nan")) for k in n}


def score_all(gt, pred, models, datasets, conf=0.25, small_m2=10.0):
    res = {}
    for m in models:
        for ds in datasets:
            gts, preds = tile_data(gt, pred, ds, m)
            tile_m = np.median([d["w"] for d in gt[ds]["tiles"].values()]) * gt[ds]["gsd_m"]
            ev = M.evaluate(preds, gts, conf, tile_m, 0.5)
            rec = recall_small_large(gt, ds, gts, preds, conf, small_m2)
            res[(m, ds)] = dict(
                n_gt=ev["n_gt"], ap50=ev["ap50"], ap30=M.evaluate(preds, gts, conf, tile_m, 0.3)["ap50"],
                p=ev["at_conf"]["precision"], r=ev["at_conf"]["recall"], f1=ev["at_conf"]["f1"],
                area=area_f1(gt, pred, ds, m, conf)["f1"], rec_small=rec["small"], rec_large=rec["large"],
                det_per_tile=float(np.mean([len([q for q in ps if q[1] >= conf]) for ps in preds.values()])))
    return res


def pr_curve(gt, pred, ds, model, iou=0.5):
    gts, preds = tile_data(gt, pred, ds, model)
    pos = {t: g for t, g in gts.items() if g}
    flags, _ = M.collect(preds, pos, iou)
    for t in (t for t, g in gts.items() if not g):
        flags += [(s, False, t) for _, s in preds.get(t, [])]
    flags = sorted(flags, key=lambda x: -x[0])
    n_gt = sum(len(g) for g in pos.values())
    tp = np.cumsum([ok for _, ok, _ in flags])
    fp = np.cumsum([not ok for _, ok, _ in flags])
    return tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1)


def fmt(v, spec=".2f"):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)
