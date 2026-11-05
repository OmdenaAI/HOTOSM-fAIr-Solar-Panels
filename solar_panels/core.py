"""CPU-only chipping, polygon preservation and label generation.

For each 256×256 chip this module produces:
  images/*.png          RGB chip
  labels/*.txt          YOLO detection: `0 xc yc w h` (normalized 0..1)
  labels_seg/*.txt      YOLO segmentation: `0 x1 y1 x2 y2 ... xn yn` (normalized 0..1)
  masks/*.png           Semantic mask: 0=background, 1=solar_panel, 255=ignored
  polygons/*.geojson    Clipped source polygons in chip-local pixel coordinates
  overlays/*.png        RGB chip with axis-aligned detection boxes drawn for QA
  metadata/*.json       Chip origin, CRS, affine (where available), lineage
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box, mapping
from shapely import affinity

from .geom import polygon_parts

SIZE = 256


def _make_yolo_det(xmin: float, ymin: float, xmax: float, ymax: float, size: int = SIZE) -> str:
    """Return a YOLO detection label string `0 xc yc w h` (normalized)."""
    xc = (xmin + xmax) / (2 * size)
    yc = (ymin + ymax) / (2 * size)
    w = (xmax - xmin) / size
    h = (ymax - ymin) / size
    return f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def _make_yolo_seg(polygon, size: int = SIZE) -> str | None:
    """Return a YOLO segmentation label string `0 x1 y1 x2 y2 ...` (normalized).

    Uses the exterior ring of the (possibly simplified) polygon. Returns None
    for degenerate polygons that lack at least 3 exterior vertices.
    """
    try:
        coords = list(polygon.exterior.coords)
    except AttributeError:
        # MultiPolygon or geometry without exterior — take the largest part.
        try:
            polygon = max(polygon.geoms, key=lambda g: g.area)
            coords = list(polygon.exterior.coords)
        except Exception:
            return None
    if len(coords) < 3:
        return None
    # Drop the closing duplicate vertex (shapely always closes the ring).
    if coords[0] == coords[-1]:
        coords = coords[:-1]
    parts = []
    for x, y in coords:
        parts.append(f"{x / size:.6f} {y / size:.6f}")
    return "0 " + " ".join(parts)


def chip_image(
    image: np.ndarray,
    objects: Sequence,
    out: Path,
    prefix: str,
    *,
    size: int = SIZE,
    max_chips: int = 4,
    min_area: float = 4.0,
    keep_empty: bool = False,
    source: str = "",
    crs: str | None = None,
    transform=None,
    nodata_mask: np.ndarray | None = None,
):
    """Chip *image* into *size*×*size* tiles and generate all label formats.

    Parameters
    image:        H×W×3 uint8 numpy array.
    objects:      Shapely geometry objects in pixel coordinates of the full image.
    out:          Output directory root (subdirs are created automatically).
    prefix:       Filename prefix for all outputs.
    size:         Chip size in pixels (must be 256 for this sprint).
    max_chips:    Maximum chips to emit per image (positive chips first).
    min_area:     Minimum intersection area (pixels²) to include a clipped polygon.
    keep_empty:   If True, emit chips with no foreground (for hard-negative training).
    source:       Source image path / identifier for metadata.
    crs:          CRS string (e.g. 'EPSG:32610') if georeferenced, else None.
    transform:    Rasterio Affine transform of the source image, else None.
    nodata_mask:  Bool array same shape as image; True = valid pixel.

    Returns
    dict with keys 'chips', 'objects', 'issues'.
    """
    out = Path(out)
    for sub in ("images", "labels", "labels_seg", "masks", "polygons", "overlays", "metadata"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    h, w = image.shape[:2]
    if h < size or w < size:
        return {"chips": 0, "objects": 0, "issues": ["image smaller than chip size; skipped"]}

    created, total_boxes, issues = 0, 0, []

    # Build candidate chip positions: positive chips first, deterministic order.
    candidates = []
    for cy in range(0, h - size + 1, size):
        for cx in range(0, w - size + 1, size):
            region = box(cx, cy, cx + size, cy + size)
            hits = [
                (k, g.intersection(region))
                for k, g in enumerate(objects)
                if g.intersects(region)
            ]
            hits = [(k, g) for k, g in hits if not g.is_empty and g.area >= min_area]
            if hits or keep_empty:
                candidates.append((cx, cy, hits))
    # Positive chips first, then empty, both in row-major order.
    candidates.sort(key=lambda v: (not bool(v[2]), v[1], v[0]))

    for cx, cy, hits in candidates[:max_chips]:
        chip_name = f"{prefix}__x{cx}_y{cy}"
        chip_arr = image[cy : cy + size, cx : cx + size, :3].astype("uint8")
        chip_img = Image.fromarray(chip_arr, "RGB")
        chip_img.save(out / "images" / f"{chip_name}.png")

        # Semantic mask: 1=PV, 0=background, 255=NoData.
        sem_mask = np.zeros((size, size), dtype=np.uint8)
        if nodata_mask is not None:
            chip_nd = nodata_mask[cy : cy + size, cx : cx + size]
            sem_mask[~chip_nd] = 255

        overlay = chip_img.copy()
        dr = ImageDraw.Draw(overlay)

        det_lines, seg_lines, features = [], [], []

        for idx, intersection in hits:
            local = affinity.translate(intersection, xoff=-cx, yoff=-cy)
            if not local.is_valid:
                local = local.buffer(0)
            parts = polygon_parts(local)
            if not parts:
                issues.append(f"{chip_name}: degenerate clipped polygon index {idx}")
                continue

            # A chip edge can cut one source object into several pieces; each piece becomes its own object.
            for part in parts:
                xmin, ymin, xmax, ymax = part.bounds
                if xmax <= xmin or ymax <= ymin:
                    issues.append(f"{chip_name}: zero-area box index {idx}")
                    continue
                xmin, ymin, xmax, ymax = max(0, xmin), max(0, ymin), min(size, xmax), min(size, ymax)

                # YOLO detection label.
                det_lines.append(_make_yolo_det(xmin, ymin, xmax, ymax, size))

                # YOLO segmentation label (exterior ring only: the format cannot express holes).
                seg_line = _make_yolo_seg(part, size)
                if seg_line:
                    seg_lines.append(seg_line)

                # Semantic mask: fill the exterior, then clear the holes (e.g. Queens `notpv`) in this piece's own layer.
                # NoData pixels (255) stay NoData even where a panel covers them.
                layer = Image.new("L", (size, size), 0)
                layer_draw = ImageDraw.Draw(layer)
                layer_draw.polygon([(x, y) for x, y in part.exterior.coords], fill=1)
                for ring in part.interiors:
                    layer_draw.polygon([(x, y) for x, y in ring.coords], fill=0)
                sem_mask[(np.array(layer) == 1) & (sem_mask != 255)] = 1

                # QA overlay: draw detection box.
                dr.rectangle((xmin, ymin, xmax, ymax), outline=(255, 40, 20), width=2)

                features.append({
                    "type": "Feature",
                    "geometry": mapping(part),
                    "properties": {
                        "class_id": 0,
                        "class_name": "solar_panel",
                        "source_object_index": idx,
                        "source_image": source,
                        "clip_origin_px": [cx, cy],
                        "pixel_coordinates": True,
                    },
                })

        # Write labels.
        (out / "labels" / f"{chip_name}.txt").write_text(
            "\n".join(det_lines) + ("\n" if det_lines else ""), encoding="utf-8"
        )
        (out / "labels_seg" / f"{chip_name}.txt").write_text(
            "\n".join(seg_lines) + ("\n" if seg_lines else ""), encoding="utf-8"
        )

        # Write semantic mask.
        Image.fromarray(sem_mask, "L").save(out / "masks" / f"{chip_name}.png")

        # Write source polygons.
        (out / "polygons" / f"{chip_name}.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
            encoding="utf-8",
        )

        # Write QA overlay.
        overlay.save(out / "overlays" / f"{chip_name}.png")

        # Write metadata.
        meta: dict = {
            "source_image": source,
            "chip_name": chip_name,
            "size": [size, size],
            "chip_origin_px": [cx, cy],
            "crs": crs,
            "source_transform": list(transform)[:6] if transform is not None else None,
            "note": (
                "polygons/ geometry is chip-local pixel space, not geographic coordinates. "
                "Bradbury chips with verified TIFF affine include chip_transform."
            ),
        }
        if transform is not None:
            from rasterio.transform import Affine
            chip_transform = transform * Affine.translation(cx, cy)
            meta["chip_transform"] = list(chip_transform)[:6]
        (out / "metadata" / f"{chip_name}.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

        created += 1
        total_boxes += len(features)

    if not candidates:
        issues.append("No chips produced; check imagery/label match and source geometry")

    return {"chips": created, "objects": total_boxes, "issues": issues}
