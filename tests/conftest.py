"""Toy data for the library tests: 16 OAM chips with synthetic panels and GeoJSON labels.

The chips form a 4x4 block of zoom-21 tiles that spans four 2x2 spatial-split blocks, so the split always has a train
and a validation side. Twelve chips carry two bright rectangles ("panels"), four are empty negatives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mercantile
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

ZOOM = 21
TILE_XS = (971270, 971271, 971272, 971273)  # two 4-tile blocks along x (971270 // 4 != 971272 // 4)
TILE_YS = (998982, 998983, 998984, 998985)  # two 4-tile blocks along y
EMPTY_X = 971273  # chips of this column have no panels
CHIP_SIZE = 256
PANELS_PX = ((30, 40, 72, 64), (150, 160, 206, 190))  # x1, y1, x2, y2 in chip pixels


def tile_names() -> list[tuple[str, int, int]]:
    return [(f"OAM-{x}-{y}-{ZOOM}.tif", x, y) for x in TILE_XS for y in TILE_YS]


def panel_polygon(bounds: mercantile.LngLatBbox, box: tuple[int, int, int, int]) -> dict[str, Any]:
    """Pixel box of a chip -> EPSG:4326 polygon, using the chip's tile bounds."""
    px_lon = (bounds.east - bounds.west) / CHIP_SIZE
    px_lat = (bounds.north - bounds.south) / CHIP_SIZE
    x1, y1, x2, y2 = box
    west, east = bounds.west + x1 * px_lon, bounds.west + x2 * px_lon
    north, south = bounds.north - y1 * px_lat, bounds.north - y2 * px_lat
    return {
        "type": "Polygon",
        "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
    }


def create_toy_data(root: Path) -> dict[str, Path]:
    chips_dir = root / "chips"
    chips_dir.mkdir()
    rng = np.random.default_rng(0)
    features: list[dict[str, Any]] = []
    for name, x, y in tile_names():
        bounds = mercantile.bounds(x, y, ZOOM)
        pixels = rng.integers(20, 80, (3, CHIP_SIZE, CHIP_SIZE), dtype=np.uint8)
        if x != EMPTY_X:
            for x1, y1, x2, y2 in PANELS_PX:
                pixels[:, y1:y2, x1:x2] = rng.integers(170, 255, (3, 1, 1), dtype=np.uint8)
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"generator:source": "solar"},
                        "geometry": panel_polygon(bounds, (x1, y1, x2, y2)),
                    }
                )
        transform = from_bounds(bounds.west, bounds.south, bounds.east, bounds.north, CHIP_SIZE, CHIP_SIZE)
        with rasterio.open(
            chips_dir / name,
            "w",
            driver="GTiff",
            width=CHIP_SIZE,
            height=CHIP_SIZE,
            count=3,
            dtype="uint8",
            crs=CRS.from_epsg(4326),
            transform=transform,
        ) as dst:
            dst.write(pixels)
    labels = root / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return {"chips": chips_dir, "labels": labels}


@pytest.fixture(scope="session")
def toy_data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return create_toy_data(tmp_path_factory.mktemp("toy_fair_solar"))


@pytest.fixture(scope="session")
def toy_chips(toy_data: dict[str, Path]) -> Path:
    return toy_data["chips"]


@pytest.fixture(scope="session")
def toy_labels(toy_data: dict[str, Path]) -> Path:
    return toy_data["labels"]


class StubSession:
    """An onnxruntime-like session that puts one confident box over the first toy panel and junk elsewhere."""

    def __init__(self, score_logit: float = 6.0) -> None:
        self.score_logit = score_logit

    def get_inputs(self) -> list[Any]:
        return [type("Node", (), {"name": "input", "shape": [1, 3, 384, 384]})()]

    def get_outputs(self) -> list[Any]:
        return [type("Node", (), {"name": "labels"})(), type("Node", (), {"name": "dets"})()]

    def run(self, _names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert feeds["input"].shape == (1, 3, 384, 384)
        dets = np.full((1, 300, 4), 0.5, dtype=np.float32)
        logits = np.full((1, 300, 2), -9.0, dtype=np.float32)
        x1, y1, x2, y2 = PANELS_PX[0]
        dets[0, 0] = [
            (x1 + x2) / 2 / CHIP_SIZE,
            (y1 + y2) / 2 / CHIP_SIZE,
            (x2 - x1) / CHIP_SIZE,
            (y2 - y1) / CHIP_SIZE,
        ]
        logits[0, 0, 0] = self.score_logit
        logits[0, 1, 1] = self.score_logit  # a confident no-object slot must never become a feature
        return [logits, dets]  # deliberately in the order of get_outputs, not (dets, labels)
