"""Detection metrics for the solar benchmark, independent of any training framework.

Boxes are (x0, y0, x1, y1) in pixels. Predictions are (box, score). All functions work
on dicts keyed by tile id so per-source, per-zoom and per-size reports reuse one code path.
"""
from __future__ import annotations

from typing import Iterable

Box = tuple[float, float, float, float]
Pred = tuple[Box, float]

SIZE_BANDS_PX = ((0, 16, "<16px"), (16, 32, "16-32px"), (32, 1e9, ">32px"))


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_tile(preds: list[Pred], gts: list[Box], iou_thr: float = 0.5) -> tuple[list[tuple[float, bool]], set[int]]:
    """Greedy match by descending score. Returns [(score, is_tp)] and the matched gt indices."""
    used: set[int] = set()
    out = []
    for box, score in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = -1, iou_thr
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(box, g)
            if v >= best_iou:
                best, best_iou = j, v
        if best >= 0:
            used.add(best)
        out.append((score, best >= 0))
    return out, used


def collect(preds_by_tile: dict[str, list[Pred]], gts_by_tile: dict[str, list[Box]], iou_thr: float = 0.5):
    """Per-prediction TP flags across all tiles, plus matched-gt bookkeeping."""
    flags: list[tuple[float, bool, str]] = []
    matched: dict[str, set[int]] = {}
    for tid, gts in gts_by_tile.items():
        res, used = match_tile(preds_by_tile.get(tid, []), gts, iou_thr)
        flags += [(s, tp, tid) for s, tp in res]
        matched[tid] = used
    return flags, matched


def average_precision(flags: list[tuple[float, bool, str]], n_gt: int) -> float:
    """All-point interpolated AP (single class)."""
    if n_gt == 0:
        return 0.0
    flags = sorted(flags, key=lambda f: -f[0])
    tp = fp = 0
    prec, rec = [], []
    for _, is_tp, _ in flags:
        tp += is_tp
        fp += not is_tp
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    # make precision monotonically non-increasing, then integrate over recall
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap, prev_r = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def average_precision_weighted(flags: list[tuple[float, bool, str]], n_gt: int, empty_tiles: set[str],
                               neg_scale: float) -> float:
    """AP50 with every false positive on an empty tile counted ``neg_scale`` times.

    ``average_precision`` counts each empty-tile false positive once, while ``prf_at`` re-weights them to
    the natural prevalence; this variant applies the same weighting inside the precision-recall curve so
    AP50 and F1 describe the same population of tiles.
    """
    if n_gt == 0:
        return 0.0
    flags = sorted(flags, key=lambda f: -f[0])
    tp = fp = 0.0
    prec, rec = [], []
    for _, is_tp, tid in flags:
        if is_tp:
            tp += 1
        else:
            fp += neg_scale if tid in empty_tiles else 1.0
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap, prev_r = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def prf_at(preds_by_tile, gts_by_tile, conf: float, iou_thr: float = 0.5, neg_scale: float = 1.0) -> dict:
    """Precision/recall/F1 at a confidence threshold.

    ``neg_scale`` re-weights false positives on empty tiles. Evaluation sets keep only a
    sample of the many negative tiles, so a scale of (true negatives / sampled negatives)
    restores the natural prevalence that precision depends on.
    """
    kept = {t: [p for p in ps if p[1] >= conf] for t, ps in preds_by_tile.items()}
    flags, matched = collect(kept, gts_by_tile, iou_thr)
    tp = sum(1 for _, ok, _ in flags if ok)
    fp = sum(1 for _, ok, t in flags if not ok and gts_by_tile.get(t)) + neg_scale * sum(
        1 for _, ok, t in flags if not ok and not gts_by_tile.get(t)
    )
    n_gt = sum(len(g) for g in gts_by_tile.values())
    fn = n_gt - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(conf=conf, tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f1)


def best_f1_conf(preds_by_tile, gts_by_tile, grid: Iterable[float] | None = None, iou_thr: float = 0.5,
                 neg_scale: float = 1.0) -> dict:
    """Pick the confidence threshold on a validation set; never on the test set."""
    grid = list(grid) if grid is not None else [i / 100 for i in range(5, 96, 5)]
    return max((prf_at(preds_by_tile, gts_by_tile, c, iou_thr, neg_scale) for c in grid), key=lambda d: d["f1"])


def recall_by_size(preds_by_tile, gts_by_tile, conf: float, iou_thr: float = 0.5) -> dict:
    kept = {t: [p for p in ps if p[1] >= conf] for t, ps in preds_by_tile.items()}
    _, matched = collect(kept, gts_by_tile, iou_thr)
    out = {}
    for lo, hi, name in SIZE_BANDS_PX:
        n = hit = 0
        for tid, gts in gts_by_tile.items():
            for j, g in enumerate(gts):
                short = min(g[2] - g[0], g[3] - g[1])
                if lo <= short < hi:
                    n += 1
                    hit += j in matched[tid]
        out[name] = dict(n=n, recall=hit / n if n else None)
    return out


def fp_per_km2(preds_by_tile, negative_tiles: list[str], conf: float, tile_ground_m: float) -> dict:
    """False positives per km2 on tiles that contain no panel."""
    fp = sum(1 for t in negative_tiles for _, s in preds_by_tile.get(t, []) if s >= conf)
    area_km2 = len(negative_tiles) * tile_ground_m**2 / 1e6
    return dict(fp=fp, area_km2=area_km2, fp_per_km2=fp / area_km2 if area_km2 else None)


def evaluate(preds_by_tile, gts_by_tile, conf: float, tile_ground_m: float, iou_thr: float = 0.5,
             neg_scale: float = 1.0) -> dict:
    """Full report on one tile set. Tiles with an empty gt list are the negatives."""
    positives = {t: g for t, g in gts_by_tile.items() if g}
    negatives = [t for t, g in gts_by_tile.items() if not g]
    flags, _ = collect(preds_by_tile, positives, iou_thr)
    # AP counts false positives on negative tiles too
    for t in negatives:
        flags += [(s, False, t) for _, s in preds_by_tile.get(t, [])]
    n_gt = sum(len(g) for g in positives.values())
    return dict(
        n_tiles=len(gts_by_tile), n_positive_tiles=len(positives), n_gt=n_gt,
        ap50=average_precision(flags, n_gt),
        ap50_weighted=average_precision_weighted(flags, n_gt, set(negatives), neg_scale),
        at_conf=prf_at(preds_by_tile, gts_by_tile, conf, iou_thr, neg_scale),
        neg_scale=neg_scale,
        recall_by_size=recall_by_size(preds_by_tile, positives, conf, iou_thr),
        negatives=fp_per_km2(preds_by_tile, negatives, conf, tile_ground_m),
    )


def forgetting(before: dict, after: dict) -> dict:
    """Change in F1 and AP50 on a fixed benchmark after fine-tuning (negative = forgot)."""
    return dict(
        d_f1=after["at_conf"]["f1"] - before["at_conf"]["f1"],
        d_ap50=after["ap50"] - before["ap50"],
        rel_f1=(after["at_conf"]["f1"] - before["at_conf"]["f1"]) / before["at_conf"]["f1"] if before["at_conf"]["f1"] else None,
    )
