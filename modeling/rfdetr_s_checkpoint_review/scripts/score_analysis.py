"""How do RF-DETR and YOLO score the same panels? Checks the client's "set prediction" hypothesis from saved predictions.

    python scripts/score_analysis.py --rfdetr reports/preds_client_512.json --yolo reports/preds_yolo11s_s0_320.json \
        --data-dir data/coco_freetown --out reports/score_analysis.json

For every test box at z21: the best-IoU prediction (IoU >= 0.5) of each model and its score. Reports, per size band,
how many boxes each model localises at all (any score >= 0.001), the median score it gives them, how many
survive the model's own validation-chosen threshold, and how many boxes of the band touch a tile edge. Also counts predictions per tile at the floor, to show the
"chance match" effect of RF-DETR's 300 queries against YOLO's post-NMS boxes.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_rfdetr import read_coco_gts  # noqa: E402
from solar_modeling.metrics import SIZE_BANDS_PX, iou  # noqa: E402


def best_match(preds, gt, thr=0.5):
    best, best_s = 0.0, None
    for box, s in preds:
        v = iou(tuple(box), gt)
        if v >= thr and (best_s is None or s > best_s):
            best, best_s = v, s
    return best_s


def analyse(preds, gts, conf, edge_px=0.5, tile=256):
    rows = []
    for tid, boxes in gts.items():
        for g in boxes:
            short = min(g[2] - g[0], g[3] - g[1])
            edge = g[0] <= edge_px or g[1] <= edge_px or g[2] >= tile - edge_px or g[3] >= tile - edge_px
            rows.append(dict(tile=tid, short=short, edge=edge, score=best_match(preds.get(tid, []), g)))
    out = {}
    for lo, hi, name in SIZE_BANDS_PX:
        band = [r for r in rows if lo <= r["short"] < hi]
        found = [r["score"] for r in band if r["score"] is not None]
        out[name] = dict(
            n=len(band), touching_edge=sum(r["edge"] for r in band), localised_any_score=len(found),
            median_score_when_found=round(statistics.median(found), 3) if found else None,
            above_chosen_conf=sum(s >= conf for s in found),
            recall_at_conf=round(sum(s >= conf for s in found) / len(band), 3) if band else None,
            score_quartiles=[round(q, 3) for q in statistics.quantiles(found, n=4)] if len(found) > 3 else None,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfdetr", type=Path, required=True)
    ap.add_argument("--yolo", type=Path, required=True)
    ap.add_argument("--rfdetr-conf", type=float, default=0.6, help="threshold chosen on validation for RF-DETR")
    ap.add_argument("--yolo-conf", type=float, default=0.5, help="threshold chosen on validation for YOLO11s")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ann = a.data_dir / "test" / "_annotations.coco.json"
    if not ann.exists():
        ap.error(f"{ann} not found; run scripts/convert_yolo_to_coco.py first")
    for path in (a.rfdetr, a.yolo):
        if not path.exists():
            ap.error(f"predictions not found: {path} (saved by evaluate_rfdetr.py --save-preds or predict_yolo.py)")
    gts = read_coco_gts(ann)
    positives = {t: g for t, g in gts.items() if g}
    report = {}
    for name, path, conf in (("rfdetr", a.rfdetr, a.rfdetr_conf), ("yolo11s", a.yolo, a.yolo_conf)):
        preds = json.loads(path.read_text(encoding="utf-8"))["preds"]["test_z21"]
        per_tile = [len(preds.get(t, [])) for t in gts]
        report[name] = dict(
            conf=conf, preds_per_tile_at_floor=round(statistics.mean(per_tile), 1),
            preds_per_tile_at_conf=round(statistics.mean([sum(s >= conf for _, s in preds.get(t, [])) for t in gts]), 2),
            by_size=analyse(preds, positives, conf),
        )
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, r in report.items():
        print(f"{name}: {r['preds_per_tile_at_floor']} boxes/tile at 0.001, {r['preds_per_tile_at_conf']} at conf {r['conf']}")
        for band, v in r["by_size"].items():
            print(f"  {band:8} n={v['n']:3} edge={v['touching_edge']:3} localised={v['localised_any_score']:3} median score={v['median_score_when_found']} "
                  f"quartiles={v['score_quartiles']} recall@conf={v['recall_at_conf']}")


if __name__ == "__main__":
    main()
