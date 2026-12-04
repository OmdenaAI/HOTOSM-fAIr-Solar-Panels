"""Plumbing tests shared by the RF-DETR task folders: scorer metrics, zoom degradation, COCO reading and clear messages
when the data or the weights are missing (no dataset needed)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_rfdetr as er  # noqa: E402
from solar_modeling import metrics as M  # noqa: E402


def test_weighted_ap_counts_empty_tile_false_positives_neg_scale_times():
    flags = [(0.9, True, "a"), (0.8, False, "empty"), (0.7, True, "b")]
    plain = M.average_precision(flags, 2)
    weighted = M.average_precision_weighted(flags, 2, {"empty"}, 10.0)
    assert weighted < plain
    assert M.average_precision_weighted(flags, 2, set(), 10.0) == pytest.approx(plain)  # no empty tiles: identical
    assert M.average_precision_weighted([], 0, set(), 10.0) == 0.0


def test_evaluate_reports_plain_and_weighted_ap50_and_the_threshold_block():
    gts = {"t1": [(10, 10, 40, 40)], "empty": []}
    preds = {"t1": [((11, 11, 41, 41), 0.9)], "empty": [((0, 0, 20, 20), 0.6)]}
    r = M.evaluate(preds, gts, conf=0.5, tile_ground_m=18.9, neg_scale=23.0)
    assert r["n_tiles"] == 2 and r["n_positive_tiles"] == 1 and r["n_gt"] == 1
    assert r["ap50"] == pytest.approx(1.0) and r["ap50_weighted"] == pytest.approx(1.0)
    assert r["at_conf"]["tp"] == 1 and r["at_conf"]["fp"] == pytest.approx(23.0)  # the empty-tile box weighs neg_scale
    assert r["negatives"]["fp"] == 1 and r["recall_by_size"][">32px"]["recall"] is None
    assert r["recall_by_size"]["16-32px"]["recall"] == 1.0


def test_threshold_is_chosen_on_the_grid_given():
    gts = {"t1": [(10, 10, 40, 40)]}
    preds = {"t1": [((11, 11, 41, 41), 0.55), ((100, 100, 120, 120), 0.3)]}
    best = M.best_f1_conf(preds, gts, grid=[0.1, 0.5, 0.7])
    assert best["conf"] == 0.5 and best["f1"] == 1.0


def test_degrade_keeps_the_tile_size_and_is_identity_at_native_zoom():
    img = Image.new("RGB", (256, 256), (10, 20, 30))
    assert er.degrade(img, 0) is img
    for shift in (1, 2, 3):
        assert er.degrade(img, shift).size == (256, 256)


def test_read_coco_gts_converts_xywh_to_corners_and_keeps_empty_tiles(tmp_path):
    coco = dict(
        images=[dict(id=0, file_name="a.png", width=256, height=256), dict(id=1, file_name="b.png", width=256, height=256)],
        annotations=[dict(id=0, image_id=0, category_id=0, bbox=[10, 20, 30, 40])],
        categories=[dict(id=0, name="solar_panel")],
    )
    f = tmp_path / "_annotations.coco.json"
    f.write_text(json.dumps(coco), encoding="utf-8")
    assert er.read_coco_gts(f) == {"a": [(10, 20, 40, 60)], "b": []}


def _coco(tmp_path, split_dir, stems, boxes_for):
    d = tmp_path / split_dir
    d.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i, s in enumerate(stems):
        Image.new("RGB", (256, 256)).save(d / f"{s}.png")
        images.append(dict(id=i, file_name=f"{s}.png", width=256, height=256))
        for b in boxes_for.get(s, []):
            anns.append(dict(id=len(anns), image_id=i, category_id=0, bbox=b))
    (d / "_annotations.coco.json").write_text(json.dumps(dict(images=images, annotations=anns, categories=[dict(id=0, name="solar_panel")])), encoding="utf-8")


def test_split_check_passes_on_a_matching_set_and_stops_on_a_mismatch(tmp_path):
    _coco(tmp_path, "valid", ["v1", "v2"], {"v1": [[10, 10, 20, 20]]})
    _coco(tmp_path, "test", ["t1", "t2", "t3"], {"t1": [[10, 10, 20, 20], [50, 50, 20, 20]]})
    manifest = dict(tile_ground_m=18.9, splits=dict(val=dict(positives=1, negatives=1, boxes=1, neg_scale=2.0),
                                                     test=dict(positives=1, negatives=2, boxes=2, neg_scale=3.0)))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _, sets, tile_ground_m = er.load_sets(tmp_path)
    assert tile_ground_m == 18.9
    assert sets["splits"]["test"] == dict(tiles=3, positive_tiles=1, boxes=2, neg_scale=3.0, checked_against="manifest.json and the image files")
    manifest["splits"]["test"]["boxes"] = 5  # the manifest no longer matches the annotations
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SystemExit, match="differ from manifest.json"):
        er.load_sets(tmp_path)
    manifest["splits"]["test"]["boxes"] = 2
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "test" / "t3.png").unlink()  # an image listed in the annotations has no file
    with pytest.raises(SystemExit, match="do not match"):
        er.load_sets(tmp_path)


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


def test_scorer_and_converter_stop_with_clear_messages_without_data(tmp_path):
    scorer = ROOT / "scripts" / "evaluate_rfdetr.py"
    out = _run(scorer, "--weights", tmp_path / "none.pth", "--data-dir", tmp_path)
    assert out.returncode != 0 and "weights not found" in out.stderr
    (tmp_path / "w.pth").write_bytes(b"x")
    out = _run(scorer, "--weights", tmp_path / "w.pth", "--data-dir", tmp_path)
    assert out.returncode != 0 and "manifest.json" in out.stderr
    out = _run(ROOT / "scripts" / "convert_yolo_to_coco.py", "--src", tmp_path, "--dst", tmp_path / "out")
    assert out.returncode != 0 and "manifest.json" in out.stderr
