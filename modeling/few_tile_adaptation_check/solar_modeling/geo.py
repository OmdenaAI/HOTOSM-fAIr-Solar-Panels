"""Web-Mercator tile geometry and label conversion for fAIr / OAM XYZ tiles.

HOT's dataset stores one GeoJSON (lon/lat) per 256 px tile. YOLO needs pixel boxes, so
polygons are projected into the tile's pixel frame and boxed with float bounds (the
Solar plan asks for float, not integer, bounds: one pixel is 7-13% of a 15 px array).
"""
from __future__ import annotations

import math

TILE = 256
EQUATOR_M_PER_PX_Z0 = 156543.03392804097


def tile_bounds(x: int, y: int, z: int) -> tuple[float, float, float, float]:
    """(west, south, east, north) in degrees for an XYZ tile."""
    n = 2.0**z

    def lon(tx):
        return tx / n * 360.0 - 180.0

    def lat(ty):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))

    return lon(x), lat(y + 1), lon(x + 1), lat(y)


def lonlat_to_px(lon: float, lat: float, x: int, y: int, z: int, size: int = TILE) -> tuple[float, float]:
    n = 2.0**z
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return (fx - x) * size, (fy - y) * size


def gsd_m(z: int, lat_deg: float) -> float:
    """Nominal Web-Mercator metres per pixel for a 256 px tile at latitude lat_deg."""
    return EQUATOR_M_PER_PX_Z0 * math.cos(math.radians(lat_deg)) / 2.0**z


def _polygons(geom: dict) -> list[list]:
    if geom.get("type") == "Polygon":
        return [geom["coordinates"]]
    if geom.get("type") == "MultiPolygon":
        return list(geom["coordinates"])
    return []


def feature_collection_to_boxes(
    fc: dict, x: int, y: int, z: int, size: int = TILE, min_side_px: float = 3.0
) -> list[tuple[float, float, float, float]]:
    """Axis-aligned pixel boxes (x0, y0, x1, y1), clipped to the tile, one per polygon part.

    Parts whose clipped box is thinner than ``min_side_px`` are dropped; that threshold
    must be documented wherever results are reported.
    """
    boxes = []
    for feat in fc.get("features", []):
        for poly in _polygons(feat.get("geometry") or {}):
            pts = [lonlat_to_px(c[0], c[1], x, y, z, size) for c in poly[0]]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, x1 = max(0.0, min(xs)), min(float(size), max(xs))
            y0, y1 = max(0.0, min(ys)), min(float(size), max(ys))
            if x1 - x0 >= min_side_px and y1 - y0 >= min_side_px:
                boxes.append((x0, y0, x1, y1))
    return boxes


def boxes_to_yolo(boxes: list[tuple[float, float, float, float]], size: int = TILE, cls: int = 0) -> str:
    lines = []
    for x0, y0, x1, y1 in boxes:
        lines.append(f"{cls} {(x0 + x1) / 2 / size:.6f} {(y0 + y1) / 2 / size:.6f} {(x1 - x0) / size:.6f} {(y1 - y0) / size:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")
