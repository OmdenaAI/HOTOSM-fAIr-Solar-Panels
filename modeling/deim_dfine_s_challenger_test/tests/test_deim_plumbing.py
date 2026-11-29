"""Plumbing tests for the DEIM trial that need neither the data nor the DEIM clone: the config files, the patch and
clear messages from the scripts."""
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "deim" / "configs"


def load(name):
    return yaml.safe_load((CFG / name).read_text(encoding="utf-8"))


def test_run_config_carries_the_deltas_and_includes_the_upstream_file():
    base = load("deim_dfine_s_512_freetown.yml")
    assert base["__include__"] == ["../DEIM/configs/deim_dfine/deim_hgnetv2_s_coco.yml", "./freetown_detection.yml"]
    assert base["eval_spatial_size"] == [512, 512] and base["train_dataloader"]["total_batch_size"] == 4
    assert base["lrsheduler"] == "flatcosine" and base["warmup_iter"] == 1000 and base["use_ema"] and base["use_amp"]
    assert base["optimizer"]["lr"] == 0.0001 and base["optimizer"]["params"][0]["lr"] == 0.00002
    ops = [o["type"] for o in base["train_dataloader"]["dataset"]["transforms"]["ops"]]
    assert ops[0] == "Mosaic" and "RandomHorizontalFlip" in ops and "RandomVerticalFlip" not in ops
    assert base["train_dataloader"]["dataset"]["transforms"]["ops"][0]["output_size"] == 256


def test_sixteen_epoch_overlay_includes_the_run_config_and_scales_the_schedule():
    ov = load("deim_dfine_s_512_freetown_16ep.yml")
    assert ov["__include__"] == ["./deim_dfine_s_512_freetown.yml"]
    assert ov["epoches"] == 16 and ov["flat_epoch"] == 2 + 14 // 2 and ov["no_aug_epoch"] == 2
    assert ov["train_dataloader"]["dataset"]["transforms"]["policy"]["epoch"] == [2, 8, 14]
    assert ov["train_dataloader"]["collate_fn"]["mixup_epochs"] == [2, 8]
    assert ov["train_dataloader"]["collate_fn"]["stop_epoch"] == 14
    data = load("freetown_detection.yml")
    assert data["num_classes"] == 1 and data["remap_mscoco_category"] is False
    assert data["train_dataloader"]["dataset"]["ann_file"] == "data/coco_freetown/train/_annotations.coco.json"


def test_patch_aliases_the_three_transform_classes():
    diff = (CFG.parent / "patches" / "torchvision_0.21_transform_hooks.diff").read_text(encoding="utf-8")
    added = [l for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
    assert len(added) == 7
    for cls in ("PadToSize", "ConvertBoxes", "ConvertPILImage"):
        assert f"{cls}.transform = {cls}._transform" in diff
    assert "PadToSize.make_params = PadToSize._get_params" in diff


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=ROOT)


def test_scripts_stop_with_clear_messages_without_the_clone_or_the_data(tmp_path):
    scorer = ROOT / "scripts" / "evaluate_deim.py"
    assert "--weights" in _run(scorer, "--help").stdout
    out = _run(scorer, "--weights", tmp_path / "none.pth", "--data-dir", tmp_path)
    assert out.returncode != 0 and ("deim/DEIM" in out.stderr or "weights not found" in out.stderr)
    lat = ROOT / "scripts" / "cpu_latency.py"
    assert "--model" in _run(lat, "--help").stdout
    out = _run(lat, "--model", "deim", "--name", "x", "--weights", tmp_path / "none.pth")
    assert out.returncode != 0 and "weights not found" in out.stderr
    (tmp_path / "w.pth").write_bytes(b"x")
    out = _run(lat, "--model", "rfdetr", "--name", "x", "--weights", tmp_path / "w.pth", "--data-dir", tmp_path)
    assert out.returncode != 0 and "_annotations.coco.json" in out.stderr
    if not (ROOT / "data" / "coco_freetown" / "manifest.json").exists():
        out = _run(ROOT / "deim" / "make_smoke_subsets.py")
        assert out.returncode != 0 and "manifest.json" in out.stderr
