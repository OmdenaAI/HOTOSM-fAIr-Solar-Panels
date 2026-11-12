"""The ablation runner builds the right commands without needing a GPU."""
import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_init_ablation", ROOT / "scripts" / "run_init_ablation.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
CFG = yaml.safe_load((ROOT / "configs" / "init_ablation.yaml").read_text(encoding="utf-8"))


def test_arms_differ_only_in_weights_and_batch():
    cmds = {a: runner.commands(CFG, a, 0, False)[0] for a in CFG["arms"]}
    a, b = cmds["coco_yolo26l"], cmds["eadx_yolo26l"]
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert [a[i - 1] for i in diff if a[i - 1] == "--weights"] == ["--weights"]   # weights differ
    assert len(diff) == 2                                                          # and the run name; nothing else


def test_seed_and_names():
    train, evaluate, out = runner.commands(CFG, "eadx_yolo26l", 2, False)
    assert "seed=2" in train and "abl_eadx_yolo26l_s2" in train
    assert out.name == "eval_abl_eadx_yolo26l_s2.json"
    assert evaluate[evaluate.index("--imgsz") + 1] == str(CFG["imgsz"])


def test_smoke_is_small_and_separate():
    train, _, out = runner.commands(CFG, "coco_yolo11s", 0, True)
    assert "epochs=1" in train and "fraction=0.05" in train
    assert "smoke" in out.name


def test_starting_weights_exist_for_the_solar_arm():
    w = ROOT / CFG["arms"]["eadx_yolo26l"]["weights"]
    if not w.exists():
        pytest.skip(f"eadx weights not downloaded: {w}")
    assert w.is_file()
