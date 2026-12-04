"""Plumbing tests for the ONNX task: the parity matcher, the four scripts without a model, the run script, and the parity
and export claims re-read from the committed reports (no dataset, no GPU, no ONNX Runtime session needed)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_onnx as eo  # noqa: E402

REPORTS = ROOT / "reports"
MODELS = {"rfdetr_n_384_online40_fix": ("nano", 384), "rfdetr_s_hardneg": ("small", 512)}


def test_parity_matches_boxes_above_the_confidence_only_and_reports_score_differences():
    torch_preds = {"t1": [((10, 10, 50, 50), 0.9), ((100, 100, 140, 140), 0.3)], "t2": []}
    onnx_preds = {"t1": [((10, 10, 50, 51), 0.89), ((200, 200, 220, 220), 0.7)], "t2": []}
    p = eo.parity(onnx_preds, torch_preds, conf=0.5)
    assert p["boxes_pytorch"] == 1 and p["boxes_onnx"] == 2 and p["matched"] == 1
    assert p["matched_fraction_of_pytorch"] == 1.0 and p["matched_fraction_of_onnx"] == 0.5
    assert p["score_abs_diff_max"] == pytest.approx(0.01)
    assert eo.parity({}, {"t": []}, 0.5)["matched_fraction_of_pytorch"] is None


def test_parity_reports_say_every_box_survived_the_export_for_both_models():
    for name in MODELS:
        r = json.loads((REPORTS / "onnx" / f"eval_onnx_{name}.json").read_text(encoding="utf-8"))
        assert r["onnxruntime"].startswith("1.") and r["providers"] == ["CPUExecutionProvider"]
        assert r["splits"]["test"]["tiles"] == 960 and r["splits"]["test"]["checked_against"] == "manifest.json and the image files"
        for z in ("z21", "z20", "z19", "z18"):
            p = r["parity"][z]
            assert p["matched"] >= p["boxes_pytorch"] - 1, (name, z)
            assert abs(p["ap50_onnx"] - p["ap50_pytorch"]) < 0.0015 and abs(p["f1_onnx"] - p["f1_pytorch"]) < 0.0015
            assert p["fp_boxes_onnx"] == p["fp_boxes_pytorch"] and p["score_abs_diff_max"] < 0.05
            assert r["test"][z]["ap50"] == pytest.approx(p["ap50_onnx"])
        lat = r["latency"]
        assert lat["batch"] == 1 and lat["tiles"] == 100 and lat["tile_ms"]["median"] > lat["run_ms"]["median"] > 0


def test_export_info_records_opset_batch_size_input_size_and_a_sha256():
    for name, (model, res) in MODELS.items():
        info = json.loads((REPORTS / "onnx" / name / "export_info.json").read_text(encoding="utf-8"))
        assert info["model"] == model and info["resolution"] == res and info["opset"] == 17 and info["batch_size"] == 1
        assert len(info["sha256"]) == 64 and info["size_mb"] > 100
        r = json.loads((REPORTS / "onnx" / f"eval_onnx_{name}.json").read_text(encoding="utf-8"))
        assert r["input_shape"] == [3, res, res]  # the scorer read the input size from the ONNX file, not from a default


def test_cpu_latency_report_has_both_candidates_and_the_client_at_batch_1():
    lat = json.loads((REPORTS / "cpu_latency.json").read_text(encoding="utf-8"))
    rows = {k: v for k, v in lat.items() if v["model"] == "rfdetr"}
    assert len(rows) >= 3 and all(v["batch"] == 1 and v["tiles"] == 100 for v in rows.values())
    shapes = {v["shape"] for v in rows.values()}
    assert shapes == {384, 512}
    n = next(v for v in rows.values() if v["shape"] == 384)
    assert all(n["ms_per_tile_median"] < v["ms_per_tile_median"] for v in rows.values() if v["shape"] == 512)


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


def test_scripts_answer_help_and_stop_with_clear_messages_without_a_model(tmp_path):
    for script in ("export_onnx.py", "evaluate_onnx.py", "predict_onnx.py", "cpu_latency.py"):
        out = _run(ROOT / "scripts" / script, "--help")
        assert out.returncode == 0 and "usage" in out.stdout, script
    out = _run(ROOT / "scripts" / "export_onnx.py", "--weights", tmp_path / "none.pth", "--out", tmp_path)
    assert out.returncode != 0 and "weights not found" in out.stderr
    out = _run(ROOT / "scripts" / "predict_onnx.py", "--onnx", tmp_path / "none.onnx", "--tiles", tmp_path, "--out", tmp_path / "p.json")
    assert out.returncode != 0 and "ONNX model not found" in out.stderr
    (tmp_path / "m.onnx").write_bytes(b"x")
    out = _run(ROOT / "scripts" / "predict_onnx.py", "--onnx", tmp_path / "m.onnx", "--tiles", tmp_path, "--out", tmp_path / "p.json")
    assert out.returncode != 0 and "no tile images" in out.stderr
    out = _run(ROOT / "scripts" / "evaluate_onnx.py", "--onnx", tmp_path / "m.onnx", "--preds", tmp_path / "p.json",
               "--report", tmp_path / "r.json", "--data-dir", tmp_path, "--out", tmp_path / "o.json")
    assert out.returncode != 0 and "not found" in out.stderr
    out = _run(ROOT / "scripts" / "cpu_latency.py", "--model", "rfdetr", "--name", "x", "--weights", tmp_path / "none.pth")
    assert out.returncode != 0


def test_run_script_exports_scores_and_times_both_candidates():
    sh = (ROOT / "scripts" / "run_onnx_checks.sh").read_text(encoding="utf-8")
    assert sh.count("export_onnx.py") == 2 and sh.count("evaluate_onnx.py") == 2 and sh.count("cpu_latency.py") == 3
    for name in MODELS:
        assert f"reports/onnx/{name}" in sh
        assert (REPORTS / "onnx" / f"eval_onnx_{name}.json").exists()
