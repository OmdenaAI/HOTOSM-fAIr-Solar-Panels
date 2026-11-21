"""Plumbing tests for the tiled-inference evaluation: crop geometry, box mapping, merging and clear messages (no dataset needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import evaluate_tiled as et  # noqa: E402

WEIGHTS = ROOT / "weights" / "yolo11s_coco_seed0_320_best.pt"


def test_crop_origins_cover_the_tile_without_leaving_it():
    quad = et.crop_origins(**et.QUAD)
    assert quad == [(0, 0), (128, 0), (0, 128), (128, 128)]
    over = et.crop_origins(**et.OVERLAP)
    assert len(over) == 4 and all(x + et.OVERLAP["crop"] <= 256 and y + et.OVERLAP["crop"] <= 256 for x, y in over)
    covered = np.zeros((256, 256), bool)
    for x, y in over:
        covered[y : y + 160, x : x + 160] = True
    assert covered.all()  # no pixel of the tile is missed


def test_merge_keeps_the_best_of_overlapping_boxes_and_all_distant_ones():
    boxes = [((10, 10, 40, 40), 0.9), ((12, 12, 41, 41), 0.6), ((100, 100, 130, 130), 0.5)]
    kept = et.merge(boxes, 0.45)
    assert [b[1] for b in kept] == [0.9, 0.5]
    assert et.merge(boxes[:1], 0.45) == boxes[:1] and et.merge([], 0.45) == []


def test_summarize_and_run_stop_with_clear_messages(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        et.summarize(tmp_path / "none.json")

    class A:
        weights = tmp_path / "none.pt"
        data_dir = tmp_path
        missing_labels = "error"
        imgsz = None
        latency_chips = 0
        out = tmp_path / "r.json"
        force = False

    with pytest.raises(SystemExit, match="not found"):
        et.run(A)
    (tmp_path / "w.pt").write_bytes(b"x")
    A.weights = tmp_path / "w.pt"
    with pytest.raises(SystemExit, match="manifest.json"):
        et.run(A)
    assert not (tmp_path / "r.json").exists()


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="checkpoint not present")
def test_boxes_are_mapped_back_to_tile_pixels_and_every_arm_is_returned(tmp_path):
    from ultralytics import YOLO

    rng = np.random.default_rng(0)
    paths = {}
    for i in range(2):
        p = tmp_path / f"t{i}.png"
        Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(p)
        paths[f"t{i}"] = p
    model = YOLO(str(WEIGHTS))
    out = et.predict_arms(model, paths, sorted(paths), 0, 320, 0.45, "cpu")
    assert set(out) == set(et.ARMS) and all(set(v) == set(paths) for v in out.values())
    for arm in out.values():
        for boxes in arm.values():
            for (x1, y1, x2, y2), score in boxes:
                assert -1 <= x1 < x2 <= 257 and -1 <= y1 < y2 <= 257 and 0 <= score <= 1  # inside the 256 px tile
    # merging the crop boxes with the plain boxes can only add boxes that survive NMS: never more than the union
    for t in paths:
        assert len(out["tiled_plus_full"][t]) <= len(out["tiled"][t]) + len(out["plain"][t])


def test_report_summary_prints_every_arm(tmp_path, capsys):
    cell = dict(ap50=0.8, at_conf=dict(precision=0.7, recall=0.6, f1=0.65), recall_by_size={"<16px": dict(recall=0.1), "16-32px": dict(recall=0.5), ">32px": dict(recall=0.9)},
                negatives=dict(fp_per_km2=10.0))
    arms = {a: dict(conf_chosen_on_val=0.5, val={z: cell for z in ("z21", "z20", "z19", "z18")}, test={z: cell for z in ("z21", "z20", "z19", "z18")}) for a in et.ARMS}
    lat = {a: dict(median_ms=10.0, p95_ms=12.0, times_plain=1.0) for a in et.ARMS}
    lat["chips"] = 4
    p = tmp_path / "r.json"
    p.write_text(json.dumps(dict(arms=arms, latency_cpu=lat)))
    et.summarize(p)
    text = capsys.readouterr().out
    for label in et.LABELS.values():
        assert label in text
    assert "CPU latency" in text


def test_boxes_are_shifted_by_the_crop_origin():
    class Boxes:
        xyxy = type("T", (), {"tolist": lambda self: [[10.0, 20.0, 30.0, 40.0]]})()
        conf = type("T", (), {"tolist": lambda self: [0.7]})()

    class Result:
        boxes = Boxes()

    assert et.to_boxes(Result(), 128, 128) == [((138.0, 148.0, 158.0, 168.0), 0.7)]
    assert et.to_boxes(Result()) == [((10.0, 20.0, 30.0, 40.0), 0.7)]


def test_existing_report_is_not_overwritten_and_latency_count_is_checked(tmp_path):
    (tmp_path / "w.pt").write_bytes(b"x")
    (tmp_path / "r.json").write_text("{}")

    class A:
        weights = tmp_path / "w.pt"
        data_dir = tmp_path
        missing_labels = "error"
        imgsz = None
        latency_chips = 100
        out = tmp_path / "r.json"
        force = False

    with pytest.raises(SystemExit, match="exists"):
        et.run(A)
    A.force, A.latency_chips = True, 2
    with pytest.raises(SystemExit, match="at least 4"):
        et.run(A)
    assert (tmp_path / "r.json").read_text() == "{}"
