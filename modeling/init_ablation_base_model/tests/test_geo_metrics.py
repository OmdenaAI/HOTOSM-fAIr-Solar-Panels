import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from solar_modeling.geo import boxes_to_yolo, feature_collection_to_boxes, gsd_m, lonlat_to_px, tile_bounds  # noqa: E402
from solar_modeling.metrics import (  # noqa: E402
    average_precision, best_f1_conf, collect, evaluate, forgetting, iou, match_tile, prf_at, recall_by_size,
)

X, Y, Z = 971458, 998947, 21


def _poly(west, south, east, north):
    return {"type": "Polygon", "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]]}


def _fc(*geoms):
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": g, "properties": {}} for g in geoms]}


def test_tile_corners_map_to_pixel_corners():
    w, s, e, n = tile_bounds(X, Y, Z)
    assert lonlat_to_px(w, n, X, Y, Z) == pytest.approx((0, 0), abs=1e-6)
    assert lonlat_to_px(e, s, X, Y, Z) == pytest.approx((256, 256), abs=1e-6)


def test_polygon_inside_tile_becomes_float_box():
    w, s, e, n = tile_bounds(X, Y, Z)
    # polygon covering the centre quarter of the tile in lon, and the top half in lat-ish pixel terms
    cx0, cx1 = w + (e - w) * 0.25, w + (e - w) * 0.75
    box = feature_collection_to_boxes(_fc(_poly(cx0, s, cx1, n)), X, Y, Z)[0]
    assert box[0] == pytest.approx(64, abs=0.01) and box[2] == pytest.approx(192, abs=0.01)
    assert box[1] == pytest.approx(0, abs=0.01) and box[3] == pytest.approx(256, abs=0.01)


def test_polygon_crossing_edge_is_clipped_and_tiny_parts_dropped():
    w, s, e, n = tile_bounds(X, Y, Z)
    big = _poly(w - 1e-4, s, w + (e - w) * 0.5, n)  # starts left of the tile
    sliver = _poly(w + (e - w) * 0.9, s, w + (e - w) * 0.9 + 1e-9, n)
    boxes = feature_collection_to_boxes(_fc(big, sliver), X, Y, Z)
    assert len(boxes) == 1 and boxes[0][0] == 0.0


def test_yolo_lines_are_normalised():
    line = boxes_to_yolo([(64, 0, 192, 256)]).strip().split()
    assert [float(v) for v in line] == pytest.approx([0, 0.5, 0.5, 0.5, 1.0])
    assert boxes_to_yolo([]) == ""


def test_gsd_values_match_the_plan_table():
    assert gsd_m(19, 0) == pytest.approx(0.2986, abs=1e-3)
    assert gsd_m(18, 27.6) == pytest.approx(0.529, abs=2e-3)
    assert gsd_m(21, 8.47) == pytest.approx(0.0738, abs=1e-3)


def test_iou_and_greedy_matching():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    res, used = match_tile([((0, 0, 10, 10), 0.9), ((1, 1, 10, 10), 0.8)], [(0, 0, 10, 10)])
    assert [ok for _, ok in res] == [True, False] and used == {0}  # one gt can be matched once


def test_average_precision_perfect_and_with_false_positive():
    gts = {"a": [(0, 0, 10, 10)], "b": [(5, 5, 20, 20)]}
    perfect = {"a": [((0, 0, 10, 10), 0.9)], "b": [((5, 5, 20, 20), 0.8)]}
    flags, _ = collect(perfect, gts)
    assert average_precision(flags, 2) == pytest.approx(1.0)
    noisy = {**perfect, "b": perfect["b"] + [((100, 100, 120, 120), 0.95)]}
    flags, _ = collect(noisy, gts)
    assert average_precision(flags, 2) < 1.0


def test_threshold_is_picked_on_validation_and_scored_elsewhere():
    gts = {"a": [(0, 0, 10, 10)], "n": []}
    preds = {"a": [((0, 0, 10, 10), 0.8)], "n": [((50, 50, 60, 60), 0.3)]}
    best = best_f1_conf(preds, gts)
    assert best["f1"] == 1.0 and best["conf"] >= 0.3


def test_evaluate_reports_negatives_and_size_bands():
    gts = {"a": [(0, 0, 10, 10), (0, 100, 40, 140)], "n1": [], "n2": []}
    preds = {"a": [((0, 0, 10, 10), 0.9)], "n1": [((5, 5, 20, 20), 0.9)]}
    rep = evaluate(preds, gts, conf=0.5, tile_ground_m=100.0)
    assert rep["n_gt"] == 2 and rep["at_conf"]["tp"] == 1 and rep["at_conf"]["fp"] == 1
    assert rep["negatives"]["fp"] == 1 and rep["negatives"]["area_km2"] == pytest.approx(0.02)
    assert rep["recall_by_size"]["<16px"]["recall"] == 1.0 and rep["recall_by_size"][">32px"]["recall"] == 0.0


def test_negative_scale_restores_natural_precision():
    gts = {"a": [(0, 0, 10, 10)], "n": []}
    preds = {"a": [((0, 0, 10, 10), 0.9)], "n": [((5, 5, 20, 20), 0.9)]}
    raw = prf_at(preds, gts, 0.5)
    scaled = prf_at(preds, gts, 0.5, neg_scale=50)  # 1 sampled negative stands for 50
    assert raw["precision"] == pytest.approx(0.5) and scaled["precision"] == pytest.approx(1 / 51)


def test_forgetting_sign():
    before = {"at_conf": {"f1": 0.8}, "ap50": 0.8}
    after = {"at_conf": {"f1": 0.6}, "ap50": 0.7}
    f = forgetting(before, after)
    assert f["d_f1"] == pytest.approx(-0.2) and f["rel_f1"] == pytest.approx(-0.25)
