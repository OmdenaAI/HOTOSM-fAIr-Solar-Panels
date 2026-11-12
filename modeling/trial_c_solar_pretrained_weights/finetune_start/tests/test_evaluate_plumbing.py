"""Offline check of evaluate_yolo's plumbing with a stand-in detector (no torch needed)."""
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_yolo as ev  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = _T(xyxy), _T(conf)


class _T:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return self.v


class _Result:
    def __init__(self, xyxy, conf):
        self.boxes = _Boxes(xyxy, conf)


class PerfectModel:
    """Returns the ground-truth boxes of each image, found by looking the image up by its pixel signature."""

    def __init__(self, table):
        self.table = table

    def predict(self, imgs, **kw):
        out = []
        for im in imgs:
            gts = self.table[im.getpixel((0, 0))]
            out.append(_Result([list(g) for g in gts], [0.9] * len(gts)))
        return out


def _make(tmp: Path):
    (tmp / "images").mkdir()
    (tmp / "labels").mkdir()
    table = {}
    specs = {"pos1": [(20, 20, 80, 60)], "pos2": [(100, 100, 140, 150), (10, 200, 50, 240)], "neg1": []}
    for i, (name, boxes) in enumerate(specs.items()):
        colour = (10 + i, 20, 30)
        Image.new("RGB", (256, 256), colour).save(tmp / "images" / f"{name}.png")
        (tmp / "labels" / f"{name}.txt").write_text(
            "".join(f"0 {(x0 + x1) / 512:.6f} {(y0 + y1) / 512:.6f} {(x1 - x0) / 256:.6f} {(y1 - y0) / 256:.6f}\n" for x0, y0, x1, y1 in boxes))
        table[colour] = boxes
    return table


def test_read_gts_roundtrip_and_perfect_detector(tmp_path):
    table = _make(tmp_path)
    gts = ev.read_gts(tmp_path / "labels")
    assert sorted(gts) == ["neg1", "pos1", "pos2"] and gts["neg1"] == [] and len(gts["pos2"]) == 2
    assert gts["pos1"][0] == (20.0, 20.0, 80.0, 60.0) or all(abs(a - b) < 1e-3 for a, b in zip(gts["pos1"][0], (20, 20, 80, 60)))

    preds = ev.predict(PerfectModel(table), tmp_path / "images", list(gts), 0, 640, 0.45)
    chosen = best_f1_conf(preds, gts)
    rep = evaluate(preds, gts, chosen["conf"], tile_ground_m=18.9)
    assert rep["ap50"] == 1.0 and rep["at_conf"]["f1"] == 1.0 and rep["negatives"]["fp"] == 0


def test_degrade_keeps_size_and_blurs(tmp_path):
    im = Image.new("RGB", (256, 256), (0, 0, 0))
    for x in range(0, 256, 2):
        im.putpixel((x, 5), (255, 255, 255))
    for s in (0, 1, 2, 3):
        assert ev.degrade(im, s).size == (256, 256)
    assert ev.degrade(im, 3).getpixel((100, 5))[0] < 255  # thin bright line is smeared at z18
