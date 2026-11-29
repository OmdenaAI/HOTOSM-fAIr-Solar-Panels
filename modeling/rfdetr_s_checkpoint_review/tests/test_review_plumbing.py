"""Plumbing tests for the review scripts: score analysis on synthetic boxes, the threshold grids, and clear messages
when predictions, weights or the dataset are missing (no dataset, no rfdetr, no ultralytics needed)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import score_analysis as sa  # noqa: E402


def test_best_match_returns_the_highest_score_above_the_iou_threshold():
    gt = (10, 10, 40, 40)
    preds = [((11, 11, 41, 41), 0.3), ((12, 12, 42, 42), 0.8), ((200, 200, 230, 230), 0.99)]
    assert sa.best_match(preds, gt) == 0.8
    assert sa.best_match([((200, 200, 230, 230), 0.99)], gt) is None


def test_analyse_counts_bands_edge_boxes_and_recall_at_the_threshold():
    gts = {"t1": [(0, 10, 12, 40), (50, 50, 70, 70), (100, 100, 150, 150)]}  # 12 px on the edge, 20 px, 50 px
    preds = {"t1": [((0, 10, 12, 40), 0.2), ((50, 50, 70, 70), 0.9)]}
    out = sa.analyse(preds, gts, conf=0.5)
    assert out["<16px"]["n"] == 1 and out["<16px"]["touching_edge"] == 1 and out["<16px"]["localised_any_score"] == 1
    assert out["<16px"]["above_chosen_conf"] == 0 and out["<16px"]["recall_at_conf"] == 0.0
    assert out["16-32px"]["touching_edge"] == 0 and out["16-32px"]["recall_at_conf"] == 1.0
    assert out[">32px"]["localised_any_score"] == 0 and out[">32px"]["median_score_when_found"] is None


def _run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], capture_output=True, text=True)


def test_scripts_stop_with_clear_messages_without_inputs(tmp_path):
    out = _run("predict_yolo.py", "--weights", tmp_path / "none.pt", "--data-dir", tmp_path, "--out", tmp_path / "p.json")
    assert out.returncode != 0 and "weights not found" in out.stderr
    out = _run("score_analysis.py", "--rfdetr", tmp_path / "a.json", "--yolo", tmp_path / "b.json", "--data-dir", tmp_path, "--out", tmp_path / "o.json")
    assert out.returncode != 0 and "convert_yolo_to_coco" in out.stderr
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "_annotations.coco.json").write_text(json.dumps(dict(images=[], annotations=[])), encoding="utf-8")
    out = _run("score_analysis.py", "--rfdetr", tmp_path / "a.json", "--yolo", tmp_path / "b.json", "--data-dir", tmp_path, "--out", tmp_path / "o.json")
    assert out.returncode != 0 and "predictions not found" in out.stderr
    out = _run("threshold_sweep.py", "--preds", tmp_path / "none.json", "--data-dir", tmp_path, "--out", tmp_path / "o.json")
    assert out.returncode != 0 and "predictions not found" in out.stderr


def test_committed_reports_agree_with_each_other():
    rep = json.loads((ROOT / "reports" / "eval_client_512.json").read_text(encoding="utf-8"))
    sweep = json.loads((ROOT / "reports" / "threshold_sweep_client_512.json").read_text(encoding="utf-8"))
    assert sweep["coarse_choice"]["conf"] == rep["conf_chosen_on_val"]
    assert abs(sweep["test"]["coarse"]["at_conf"]["f1"] - rep["test"]["z21"]["at_conf"]["f1"]) < 1e-9
    analysis = json.loads((ROOT / "reports" / "score_analysis.json").read_text(encoding="utf-8"))
    assert analysis["rfdetr"]["by_size"]["<16px"]["n"] == rep["test"]["z21"]["recall_by_size"]["<16px"]["n"]
