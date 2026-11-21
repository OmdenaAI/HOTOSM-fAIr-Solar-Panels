"""Plumbing tests for the EfficientNet detector: scoring rules and a one-epoch run on synthetic tiles (CPU, no ImageNet weights)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import effnet_detector as ed  # noqa: E402


def make_dataset(root: Path, n: int = 6) -> Path:
    rng = np.random.default_rng(0)
    manifest = {"tile_ground_m": 18.9, "splits": {}}
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        boxes = 0
        for i in range(n):
            Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(root / "images" / split / f"t{i}.png")
            label = "0 0.5 0.5 0.3 0.3\n" if i < 3 else ""
            boxes += 1 if label else 0
            (root / "labels" / split / f"t{i}.txt").write_text(label)
        manifest["splits"][split] = dict(positives=3, negatives=n - 3, boxes=boxes, neg_scale=2.0)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_read_split_counts_every_image_and_checks_the_manifest(tmp_path):
    root = make_dataset(tmp_path / "d")
    manifest = json.loads((root / "manifest.json").read_text())
    gts, paths, counts = ed.read_split(root, "test", manifest)
    assert len(gts) == len(paths) == counts["images"] == 6 and counts["positive_tiles"] == 3
    assert counts["manifest_checked"] == ["boxes", "images", "positive_tiles"]


def test_image_without_label_file_stops_unless_asked(tmp_path):
    root = make_dataset(tmp_path / "d")
    (root / "labels" / "test" / "t5.txt").unlink()
    with pytest.raises(SystemExit, match="no label file"):
        ed.read_split(root, "test")
    gts, _, counts = ed.read_split(root, "test", None, "negative")
    assert gts["t5"] == [] and counts["images_without_label"] == 1


def test_label_file_without_image_and_manifest_mismatch_stop(tmp_path):
    root = make_dataset(tmp_path / "d")
    manifest = json.loads((root / "manifest.json").read_text())
    (root / "labels" / "val" / "ghost.txt").write_text("")
    with pytest.raises(SystemExit, match="no image"):
        ed.read_split(root, "val", manifest)
    (root / "labels" / "val" / "ghost.txt").unlink()
    (root / "images" / "val" / "t0.png").unlink()
    (root / "labels" / "val" / "t0.txt").unlink()
    with pytest.raises(SystemExit, match="do not match manifest"):
        ed.read_split(root, "val", manifest)


def test_missing_manifest_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="manifest.json"):
        ed.load_manifest(tmp_path)


def test_one_epoch_run_writes_a_complete_report(tmp_path, monkeypatch):
    root = make_dataset(tmp_path / "data")
    monkeypatch.setattr(ed, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["effnet_detector.py", "--backbone", "b0", "--imgsz", "128", "--epochs", "1", "--batch", "2",
                                      "--data-dir", str(root), "--name", "smoke", "--no-pretrained"])
    ed.main()
    report = json.loads((tmp_path / "reports" / "eval_smoke_widegrid.json").read_text())
    assert report["imgsz"] == 128 and report["conf_chosen_on_val"] in ed.CONF_GRID
    assert set(report["val"]) == set(report["test"]) == {"z21", "z20", "z19", "z18"}
    assert report["splits"]["test"]["images"] == 6
    assert str(tmp_path) not in json.dumps(report)  # no absolute paths in a report
    assert report["train_seed"] == 0
    with pytest.raises(SystemExit, match="exists"):  # a finished run folder is never overwritten
        ed.main()


def test_rescore_without_checkpoint_or_data_gives_a_clear_message(tmp_path, monkeypatch):
    import effnet_rescore as rs

    monkeypatch.setattr(sys, "argv", ["effnet_rescore.py", "--weights", str(tmp_path / "none.pt")])
    with pytest.raises(SystemExit, match="not found"):
        rs.main()
    ck = tmp_path / "w.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["effnet_rescore.py", "--weights", str(ck), "--data-dir", str(tmp_path / "nodata")])
    with pytest.raises(SystemExit, match="manifest.json"):
        rs.main()


def test_smoke_run_is_named_as_such_and_a_too_small_limit_stops_early(tmp_path, monkeypatch):
    root = make_dataset(tmp_path / "data")
    monkeypatch.setattr(ed, "ROOT", tmp_path)
    base = ["effnet_detector.py", "--backbone", "b0", "--imgsz", "128", "--epochs", "1", "--data-dir", str(root), "--no-pretrained"]
    monkeypatch.setattr(sys, "argv", base + ["--batch", "8", "--limit", "4", "--name", "tiny"])
    with pytest.raises(SystemExit, match="fewer train tiles"):
        ed.main()
    assert not (tmp_path / "runs" / "tiny").exists()  # nothing is left behind
    monkeypatch.setattr(sys, "argv", base + ["--batch", "2", "--limit", "4", "--name", "smoke2"])
    ed.main()
    assert (tmp_path / "reports" / "eval_smoke2_smoke_widegrid.json").is_file()
    assert not (tmp_path / "reports" / "eval_smoke2_widegrid.json").exists()


def test_corrupt_checkpoint_gives_a_clear_message(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"")
    with pytest.raises(SystemExit, match="not a valid"):
        ed.load_checkpoint(bad, "b0", 128, "cpu")


def test_spaced_is_evenly_spread():
    assert ed.spaced(list(range(10)), 5) == [0, 2, 4, 6, 8] and ed.spaced(list(range(10)), 20) == list(range(10))
