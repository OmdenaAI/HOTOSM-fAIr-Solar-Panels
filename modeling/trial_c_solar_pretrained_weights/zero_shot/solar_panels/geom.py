"""Small geometry helpers shared by the chipper and the loaders."""
from __future__ import annotations

from shapely.geometry import Polygon


def polygon_parts(geom) -> list[Polygon]:
    """Polygonal pieces of any Shapely geometry (Polygon, MultiPolygon, GeometryCollection).

    Points, lines and zero-area pieces are dropped. Used after clipping or repairing a polygon, which can
    split it into several pieces or leave stray lines behind.
    """
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out += polygon_parts(g)
        return out
    return []
