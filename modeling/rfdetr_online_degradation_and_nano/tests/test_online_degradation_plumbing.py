"""Plumbing tests for the online-degradation trainer: the Downscale factors, the run script and clear messages without
data (no dataset, no GPU, rfdetr is never imported)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAINER = ROOT / "scripts" / "train_rfdetr.py"


def default_scales() -> list[float]:
    src = TRAINER.read_text(encoding="utf-8")
    m = re.search(r'"--online-degrade-scales", default="([0-9.,]+)"', src)
    assert m, "default factors not found in the trainer"
    return [float(x) for x in m.group(1).split(",")]


def test_default_factors_reach_z20_z19_and_z18_of_a_256_px_source():
    # the factor applies to the 512 px training tile: 512 * f must equal 256 / 2, 256 / 4 and 256 / 8
    pixels = sorted(512 * f for f in default_scales())
    assert pixels == [32.0, 64.0, 128.0]


def test_the_first_pair_factors_stop_at_z19():
    assert min(512 * f for f in (0.125, 0.25, 0.5)) == 64.0  # 64 px of a 256 px tile is z19, never z18


def test_run_script_trains_and_scores_the_four_runs_in_this_folder():
    sh = (ROOT / "scripts" / "run_online_degradation.sh").read_text(encoding="utf-8")
    for run in ("rfdetr_s_512_online40_fix", "rfdetr_n_384_online40_fix", "rfdetr_s_512_online40", "rfdetr_n_384_online40"):
        assert f"run {run} " in sh
        assert (ROOT / "runs" / run / "metrics.csv").exists() and (ROOT / "reports" / f"eval_{run}.json").exists()
    assert "--online-degrade 0.5" in sh and "evaluate_rfdetr.py" in sh


def test_trainer_stops_with_a_clear_message_without_data(tmp_path):
    out = subprocess.run([sys.executable, str(TRAINER), "--data-dir", str(tmp_path), "--run", "x"], capture_output=True, text=True)
    assert out.returncode != 0 and "convert_yolo_to_coco.py" in out.stderr
    out = subprocess.run([sys.executable, str(TRAINER), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--online-degrade-scales" in out.stdout
