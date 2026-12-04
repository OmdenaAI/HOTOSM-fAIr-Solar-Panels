"""Plumbing tests for the transfer task: the summary script on synthetic reports and on the committed ones, the run
script, and clear messages without data (no dataset, no GPU)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import kakuma_summary as ks  # noqa: E402

KAKUMA = ROOT / "reports" / "kakuma"


def _report(conf, val_ap, val_f1, test_ap, test_f1, fp, model="RF-DETR-N"):
    return dict(model=model, conf_chosen_on_val=conf,
                splits=dict(val=dict(tiles=45, positive_tiles=16, boxes=18, neg_scale=1.0),
                            test=dict(tiles=60, positive_tiles=30, boxes=35, neg_scale=1.0)),
                val={"z21": dict(ap50=val_ap, at_conf=dict(f1=val_f1))},
                test={"z21": dict(ap50=test_ap, at_conf=dict(f1=test_f1), negatives=dict(fp=fp))})


def test_summary_means_and_ranges_over_three_splits_and_lists_incomplete_starts(tmp_path):
    for s, (ap, f1, fp) in zip(ks.SPLITS, [(0.6, 0.5, 1), (0.8, 0.7, 0), (0.7, 0.6, 2)]):
        (tmp_path / f"eval_zs_n384_{s}.json").write_text(json.dumps(_report(0.25, ap, f1, ap, f1, fp)), encoding="utf-8")
    (tmp_path / "eval_zs_client_s_s0.json").write_text(json.dumps(_report(0.1, 0.5, 0.5, 0.5, 0.5, 1)), encoding="utf-8")  # s1, s2 missing
    out = ks.summarise(tmp_path)
    o = out["starts"]["zs_n384"]["over_splits"]
    assert o["test_ap50"] == dict(mean=pytest.approx(0.7), min=0.6, max=0.8)
    assert o["test_f1"]["mean"] == pytest.approx(0.6) and o["test_fp_boxes"]["mean"] == pytest.approx(1.0)
    assert out["missing"] == ["zs_client_s", "zs_hardneg_s", "ft_hardneg_s", "ft_n384", "ft_coco_s"]
    assert out["splits"]["s0"]["test_tiles"] == 60
    md = ks.markdown(out)
    assert "| RF-DETR-N 384, zero-shot | 0.700 (0.600 to 0.800) |" in md and "Missing" in md


def test_committed_reports_give_the_tables_in_the_readme():
    out = ks.summarise(KAKUMA)
    assert out["missing"] == []
    assert [out["splits"][s]["test_tiles"] for s in ks.SPLITS] == [66, 53, 70]
    assert all(out["splits"][s]["neg_scale"] == 1.0 for s in ks.SPLITS)  # empty tiles as staged, not re-weighted
    expected = {"zs_client_s": (0.641, 0.541), "zs_hardneg_s": (0.533, 0.473), "zs_n384": (0.753, 0.705),
                "ft_hardneg_s": (0.949, 0.911), "ft_n384": (0.947, 0.925), "ft_coco_s": (0.970, 0.925)}
    for key, (ap, f1) in expected.items():
        o = out["starts"][key]["over_splits"]
        assert o["test_ap50"]["mean"] == pytest.approx(ap, abs=0.0015), key
        assert o["test_f1"]["mean"] == pytest.approx(f1, abs=0.0015), key
    assert out["starts"]["zs_n384"]["model"] == "RF-DETR-N" and out["starts"]["zs_client_s"]["model"] == "RF-DETR-S"
    committed = json.loads((KAKUMA / "kakuma_summary.json").read_text(encoding="utf-8"))
    assert committed["starts"]["zs_n384"]["over_splits"] == out["starts"]["zs_n384"]["over_splits"]


def test_every_report_chose_its_confidence_on_the_split_validation_tiles():
    for p in sorted(KAKUMA.glob("eval_*_s?.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        assert r["conf_chosen_on_val"] == r["val_at_native"]["conf"], p.name
        assert r["splits"]["test"]["checked_against"] == "manifest.json and the image files"
        assert r["test"]["z21"]["ms_per_tile"] > 0


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


def test_scripts_answer_help_and_stop_with_clear_messages_without_data(tmp_path):
    out = _run(ROOT / "scripts" / "kakuma_summary.py", "--help")
    assert out.returncode == 0 and "usage" in out.stdout
    out = _run(ROOT / "scripts" / "kakuma_summary.py", "--reports", tmp_path, "--out", tmp_path / "s.json", "--md", tmp_path / "s.md")
    assert out.returncode != 0 and "run_kakuma_transfer.sh" in out.stderr
    out = _run(ROOT / "scripts" / "train_rfdetr.py", "--data-dir", tmp_path, "--run", "x")
    assert out.returncode != 0 and "convert_yolo_to_coco.py" in out.stderr


def test_converter_refuses_a_non_empty_destination_unless_replace_is_given(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir(); dst.mkdir()
    (src / "manifest.json").write_text("{}", encoding="utf-8")
    (dst / "stale.png").write_bytes(b"x")
    out = _run(ROOT / "scripts" / "convert_yolo_to_coco.py", "--src", src, "--dst", dst)
    assert out.returncode != 0 and "--replace" in out.stderr and (dst / "stale.png").exists()


def test_run_script_covers_three_checkpoints_three_splits_and_the_reference():
    sh = (ROOT / "scripts" / "run_kakuma_transfer.sh").read_text(encoding="utf-8")
    assert "for s in s0 s1 s2" in sh and "KAKUMA_SPLITS" in sh and "0.0497" in sh
    for key in ("zs_client_s", "zs_hardneg_s", "zs_n384", "ft_hardneg_s", "ft_n384", "ft_coco_s"):
        assert f"eval_{key}_$s.json" in sh
    for s in ks.SPLITS:
        for run in ("hardneg_s", "n384", "coco_s"):
            assert (ROOT / "runs" / f"kakuma_{s}_{run}" / "metrics.csv").exists()
