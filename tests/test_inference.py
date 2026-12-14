"""Serving path: chip reading, numpy pre/post-processing (checked against rfdetr's own helpers) and predict."""

import subprocess
import sys
from pathlib import Path

import mercantile
import numpy as np
import pytest
import rasterio

from fair_solar import inference, tiles

from .conftest import CHIP_SIZE, PANELS_PX, TILE_XS, TILE_YS, ZOOM, StubSession

rfdetr = pytest.importorskip("rfdetr", reason="the train extra is not installed")


@pytest.mark.parametrize("size", [(256, 256), (300, 200), (384, 384), (512, 640)])
def test_preprocess_matches_rfdetr(size: tuple[int, int]) -> None:
    from PIL import Image
    from rfdetr.export._runtime.preprocess import preprocess_to_nchw

    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    ours = inference.preprocess_array(rgb)
    theirs = preprocess_to_nchw(Image.fromarray(rgb), inference.INPUT_SIZE, inference.INPUT_SIZE)
    assert ours.shape == theirs.shape == (1, 3, 384, 384)
    # float32 rounding of the resize differs between platforms (Linux CI showed 3e-5 on 0.04% of the pixels);
    # 1e-4 in z-score units is 0.006 of an 8-bit level.
    np.testing.assert_allclose(ours, theirs, atol=1e-4)


@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.5])
def test_decode_matches_rfdetr(threshold: float) -> None:
    from rfdetr.export._runtime.decode import decode_detections

    rng = np.random.default_rng(2)
    dets = rng.uniform(0.0, 1.0, (300, 4)).astype(np.float32)
    logits = rng.normal(0.0, 3.0, (300, 2)).astype(np.float32)
    width, height = 256, 256
    ours = inference.decode(dets, logits, threshold, 300)
    theirs = decode_detections(dets, logits, (width, height), threshold=threshold, num_select=300)
    keep = theirs.class_id == inference.CLASS_INDEX
    expected_boxes = np.clip(theirs.xyxy[keep] / np.array([width, height, width, height], dtype=np.float32), 0, 1)
    assert len(ours) == int(keep.sum()) > 0
    np.testing.assert_allclose(ours[:, 4], theirs.confidence[keep], atol=1e-6)
    np.testing.assert_allclose(ours[:, :4], expected_boxes, atol=1e-5)
    assert np.all(np.diff(ours[:, 4]) <= 0)
    assert np.all(ours[:, 4] > threshold)


def test_decode_caps_and_filters() -> None:
    dets = np.tile(np.array([0.5, 0.5, 0.2, 0.2], dtype=np.float32), (300, 1))
    logits = np.full((300, 2), -9.0, dtype=np.float32)
    logits[:5, 0] = [4.0, 3.0, 2.0, 1.0, 0.0]  # sigmoid 0.982, 0.953, 0.881, 0.731, 0.5
    logits[7, 1] = 9.0  # confident no-object slot: never a panel
    rows = inference.decode(dets, logits, 0.5, 300)
    assert len(rows) == 4  # 0.5 is not strictly above 0.5
    assert len(inference.decode(dets, logits, 0.0, 3)) == 2  # top-3 pairs include the 9.0 no-object slot
    assert inference.postprocess((dets, logits), {"confidence_threshold": 0.9}).shape == (2, 5)


def test_predict_directory_returns_georeferenced_polygons(toy_chips: Path) -> None:
    result = inference.predict_directory(StubSession(), toy_chips, {"confidence_threshold": 0.5, "foo": "bar"})
    chips = list(toy_chips.glob("*.tif"))
    assert result["type"] == "FeatureCollection"
    assert len(result["features"]) == len(chips)  # one confident box per chip, the no-object slot dropped
    feature = result["features"][0]
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"] == {"class": 1, "confidence": round(1 / (1 + np.exp(-6.0)), 4)}
    ring = feature["geometry"]["coordinates"][0]
    assert len(ring) == 5 and ring[0] == ring[-1]
    assert all(-180 <= lon <= 180 and -90 <= lat <= 90 for lon, lat in ring)

    # The box lands on the first toy panel of its chip (within one pixel after the round trip).
    name = sorted(p.name for p in chips)[0]
    x, y, z = tiles.parse_tile(name)
    bounds = mercantile.bounds(x, y, z)
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    px_lon = (bounds.east - bounds.west) / CHIP_SIZE
    px_lat = (bounds.north - bounds.south) / CHIP_SIZE
    x1, y1, x2, y2 = PANELS_PX[0]
    assert abs((min(lons) - bounds.west) / px_lon - x1) < 1
    assert abs((max(lons) - bounds.west) / px_lon - x2) < 1
    assert abs((bounds.north - max(lats)) / px_lat - y1) < 1
    assert abs((bounds.north - min(lats)) / px_lat - y2) < 1


def test_predict_directory_threshold_zero_and_empty(toy_chips: Path, tmp_path: Path) -> None:
    result = inference.predict_directory(StubSession(score_logit=-20.0), toy_chips, {"confidence_threshold": 0})
    assert len(result["features"]) > 0
    assert inference.predict_directory(StubSession(score_logit=-20.0), toy_chips, {})["features"] == []
    with pytest.raises(FileNotFoundError):
        inference.predict_directory(StubSession(), tmp_path, {})


def test_read_chip_without_crs_uses_the_tile_frame(tmp_path: Path) -> None:
    name = f"OAM-{TILE_XS[0]}-{TILE_YS[0]}-{ZOOM}.tif"
    pixels = np.zeros((3, 64, 48), dtype=np.uint8)
    with rasterio.open(tmp_path / name, "w", driver="GTiff", width=48, height=64, count=3, dtype="uint8") as dst:
        dst.write(pixels)
    rgb, transform, crs = inference.read_chip(tmp_path / name)
    assert rgb.shape == (64, 48, 3) and crs == inference.WEB_MERCATOR
    assert transform.a > 0 and transform.e < 0
    assert inference.preprocess(tmp_path / name).shape == (1, 3, 384, 384)
    ring = inference.box_ring_wgs84(np.array([0.0, 0.0, 1.0, 1.0]), 48, 64, transform, crs)
    bounds = mercantile.bounds(TILE_XS[0], TILE_YS[0], ZOOM)
    assert ring[0] == pytest.approx([bounds.west, bounds.north], abs=1e-6)
    assert ring[2] == pytest.approx([bounds.east, bounds.south], abs=1e-6)


def test_serving_modules_import_without_torch() -> None:
    """The serving core is numpy and rasterio: importing fair_solar must not pull torch or rfdetr."""
    code = (
        "import sys, fair_solar; "
        "assert callable(fair_solar.predict_directory) and callable(fair_solar.preprocess); "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'torch', 'torchvision', 'rfdetr', 'pytorch_lightning', 'lightning', 'transformers'}); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=600)
