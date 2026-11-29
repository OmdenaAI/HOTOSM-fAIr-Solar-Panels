"""Plumbing tests for the comparison scripts: box fusion, the tile-level view and clear messages without data
(no dataset, no checkpoint, no GPU)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fuse_preds  # noqa: E402
import summary_all  # noqa: E402


def test_fusion_keeps_one_box_per_model_and_averages_their_best_scores():
    a = [((10, 10, 40, 40), 0.9), ((11, 11, 41, 41), 0.3)]  # near-duplicate low-score box must not add to the score
    b = [((12, 12, 42, 42), 0.7)]
    fused = fuse_preds.wbf([a, b], 0.55)
    assert len(fused) == 1
    box, score = fused[0]
    assert score == pytest.approx((0.9 + 0.7) / 2)
    assert 10 <= box[0] <= 12 and 40 <= box[2] <= 42  # score-weighted coordinates stay between the members


def test_a_box_only_one_model_found_keeps_half_its_score():
    only_a = [((100, 100, 130, 130), 0.8)]
    fused = fuse_preds.wbf([only_a, []], 0.55)
    assert fused == [((100, 100, 130, 130), pytest.approx(0.4))]
    assert fuse_preds.wbf([[], []], 0.55) == []


def test_tile_level_view_counts_tiles_not_boxes_and_weights_empty_tiles():
    gts = {"p1": [(1, 1, 5, 5), (10, 10, 20, 20)], "p2": [(1, 1, 5, 5)], "e1": [], "e2": []}
    preds = {"p1": [((50, 50, 60, 60), 0.9)], "e1": [((0, 0, 9, 9), 0.9)], "e2": [((0, 0, 9, 9), 0.1)]}
    r = summary_all.tile_level(preds, gts, conf=0.5, neg_scale=10.0)
    assert (r["tp"], r["fn"], r["fp"]) == (1, 1, 1)  # p1 detected by any box, p2 missed, e1 fires, e2 under threshold
    assert r["precision"] == pytest.approx(1 / 11) and r["recall"] == 0.5


def _run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], capture_output=True, text=True)


def test_scripts_stop_with_clear_messages_without_inputs(tmp_path):
    out = _run("summary_all.py", "--data-dir", tmp_path)
    assert out.returncode != 0 and "manifest.json" in out.stderr
    out = _run("zoom_threshold.py", "--weights", tmp_path / "w.pth", "--test-preds", tmp_path / "p.json", "--out", tmp_path / "o.json")
    assert out.returncode != 0 and "weights not found" in out.stderr
    (tmp_path / "w.pth").write_bytes(b"x")
    out = _run("zoom_threshold.py", "--weights", tmp_path / "w.pth", "--test-preds", tmp_path / "p.json", "--out", tmp_path / "o.json")
    assert out.returncode != 0 and "prediction file not found" in out.stderr
    out = _run("fuse_preds.py", "--preds", tmp_path / "a.json", tmp_path / "b.json", "--out", tmp_path / "o.json")
    assert out.returncode != 0 and "prediction file not found" in out.stderr
