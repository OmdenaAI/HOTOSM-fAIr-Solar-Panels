"""Plumbing tests for the Kakuma adaptation sets and their evaluation (no GPU, no model)."""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import build_kakuma_adaptation_sets as build  # noqa: E402
import evaluate_yolo as ev  # noqa: E402

# source tile -> (chips, chips with a panel)
TILES = {"kakuma_15_tile_1": (30, 20), "kakuma_15_tile_2": (30, 10), "kakuma_17_tile_1": (30, 20), "kalobeyei_01_tile_3": (30, 12),
         "kalobeyei_03_tile_4": (30, 25), "kalobeyei_03_tile_5": (30, 8), "kalobeyei_03_tile_6": (30, 15), "kalobeyei_03_tile_7": (30, 20)}


@pytest.fixture(autouse=True)
def small_limits(monkeypatch):
    monkeypatch.setattr(build, "LIMITS", dict(train_min=60, val_min=30, val_pos_min=10, test_min=50, test_pos_min=20))


@pytest.fixture
def source(tmp_path):
    for sub in ("images/val", "labels/val"):
        (tmp_path / sub).mkdir(parents=True)
    for tile, (n, pos) in TILES.items():
        for i in range(n):
            stem = f"kakuma__{tile}_chip_{i}"
            Image.new("RGB", (256, 256)).save(tmp_path / "images/val" / f"{stem}.png")
            (tmp_path / "labels/val" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n" if i < pos else "")
    (tmp_path / "images/val/pv01__other.png").write_bytes(b"")  # other sources are ignored
    return tmp_path


def test_splits_are_by_whole_tile_and_manifest_matches(source, tmp_path):
    out = tmp_path / "out"
    groups = build.read_groups(source)
    assert sum(len(v) for v in groups.values()) == 240
    for k, (test, val) in enumerate(build.choose(groups, 2, 0)):
        build.write_split(groups, out / f"s{k}", test, val)
        m = json.loads((out / f"s{k}" / "manifest.json").read_text())
        seen = {s: {p.stem.rsplit("_chip_", 1)[0] for p in (out / f"s{k}" / "images" / s).glob("*.png")} for s in ("train", "val", "test")}
        assert not (seen["train"] & seen["val"] or seen["train"] & seen["test"] or seen["val"] & seen["test"])
        for s in ("train", "val", "test"):
            assert m["splits"][s]["positives"] + m["splits"][s]["negatives"] == len(list((out / f"s{k}" / "images" / s).glob("*.png")))
    tests = [set(json.loads((out / f"s{k}" / "manifest.json").read_text())["groups"]["test"]) for k in range(2)]
    assert not tests[0] & tests[1]


def test_evaluator_accepts_the_staged_split_and_stops_on_a_mismatch(source, tmp_path):
    groups = build.read_groups(source)
    (test, val), = build.choose(groups, 1, 0)
    out = tmp_path / "s0"
    build.write_split(groups, out, test, val)
    manifest = json.loads((out / "manifest.json").read_text())
    gts, paths, counts = ev.read_split(out, "test", manifest)
    assert counts["images"] == len(gts) == len(paths) and counts["manifest_checked"]
    next((out / "labels" / "test").glob("*.txt")).unlink()
    with pytest.raises(SystemExit):
        ev.read_split(out, "test", manifest)


def test_builder_stops_without_kakuma_tiles(tmp_path):
    (tmp_path / "images/val").mkdir(parents=True)
    with pytest.raises(SystemExit):
        build.read_groups(tmp_path)
