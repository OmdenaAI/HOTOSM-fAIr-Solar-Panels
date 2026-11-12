"""Auto-download sources for Bradbury and Jiang via the Figshare / Zenodo APIs.

Each generator yields uniform tuples:
    (source_name, image_name, image_PIL, polygons, provenance)

Downloading is bounded by a Download budget (default 180 MB). Range requests are
mandatory for split-volume archives (PV03).
"""
from __future__ import annotations

import io
import json
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon, shape

from .download import Download, RemoteZip, SpansVolumes


def _mask_to_polygons_cv(mask: np.ndarray):
    """Extract polygons from a binary mask.

    Uses OpenCV contours when available (clean vertex reduction). Falls back to
    scipy connected components + rasterio shapes, then to a conservative
    bounding-box polygon if neither is available.
    """
    polygons: list = []
    omitted = 0

    try:
        import cv2

        for value in sorted(set(np.unique(mask)) - {0}):
            contours, _ = cv2.findContours(
                (mask == value).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            for contour in contours:
                coords = contour[:, 0, :].tolist()
                if len(coords) >= 3:
                    polygons.append(Polygon(coords))
                else:
                    omitted += 1
        return polygons, omitted
    except ImportError:
        pass

    # Fallback 1: scipy + rasterio.features.shapes
    try:
        from scipy.ndimage import label as cc_label
        from rasterio.features import shapes as rio_shapes

        foreground = mask != 0
        labeled, n = cc_label(foreground, structure=np.ones((3, 3), dtype=np.uint8))
        for i in range(1, n + 1):
            obj = (labeled == i).astype("uint8")
            for geom, val in rio_shapes(obj, mask=obj.astype(bool)):
                if val:
                    g = shape(geom)
                    if g.is_valid and g.area > 0:
                        polygons.append(g)
        return polygons, omitted
    except ImportError:
        pass

    # Fallback 2: scipy only, bounding-box polygon per connected component
    from scipy.ndimage import label as cc_label

    foreground = mask != 0
    labeled, n = cc_label(foreground, structure=np.ones((3, 3), dtype=np.uint8))
    for i in range(1, n + 1):
        ys, xs = np.where(labeled == i)
        if len(xs) < 3:
            omitted += 1
            continue
        xmin, xmax = int(xs.min()), int(xs.max())
        ymin, ymax = int(ys.min()), int(ys.max())
        polygons.append(
            Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
        )
    return polygons, omitted


def bradbury(download: Download, count: int):
    """Download Bradbury annotation GeoJSON + a Fresno TIFF via Figshare API."""
    metadata = download.json("https://api.figshare.com/v2/articles/3385780/versions/4", "bradbury-metadata.json")
    polygons_file = next(f for f in metadata["files"] if f["name"] == "SolarArrayPolygons.json")
    polygons = json.loads(download.get(polygons_file["download_url"], "SolarArrayPolygons.json"))["polygons"]
    imagery = download.json("https://api.figshare.com/v2/articles/3385828", "fresno-metadata.json")
    files = {Path(f["name"]).stem: f for f in imagery["files"] if f["name"].endswith(".tif")}
    candidates = sorted({p["image_name"] for p in polygons} & files.keys())
    if len(candidates) < count:
        raise ValueError("Not enough Bradbury source images with matching annotations")
    for name in candidates[:count]:
        f = files[name]
        data = download.get(f["download_url"], f["name"], limit=f["size"])
        if hashlib.md5(data).hexdigest() != f["computed_md5"]:
            raise ValueError("Bradbury TIFF checksum mismatch")
        image = Image.open(io.BytesIO(data)).convert("RGB")
        records = [p for p in polygons if p["image_name"] == name]
        annotations = [(str(p["polygon_id"]), Polygon(p["polygon_vertices_pixels"])) for p in records]
        provenance = dict(
            license="CC0-1.0",
            url=metadata["doi"],
            original_records=records,
            image_file=f,
        )
        yield "bradbury", name, image, annotations, provenance


def jiang(download: Download, count: int, subset: str):
    """Download Jiang PV01/PV03 image+mask pairs selectively from Zenodo.

    PV03 is a split-volume archive; RemoteZip reads individual members via
    byte-range requests without downloading the entire 5.6 GB dataset.
    """
    metadata = download.json("https://zenodo.org/api/records/5171712", "zenodo.json")
    files = [f for f in metadata["files"] if f["key"].startswith(subset + ".")]
    files.sort(key=lambda f: (f["key"].endswith(".zip"), f["key"]))
    archive = RemoteZip(download, files)
    images = sorted(
        n for n in archive.entries
        if n.lower().endswith(".bmp") and not n.lower().endswith("_label.bmp")
    )
    selected = 0
    for name in images:
        stem = name[:-4]
        matches = [n for n in archive.entries if Path(n).name.lower() == (Path(stem).name + "_label.bmp").lower()]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous mask: {name}")
        try:
            image_bytes = archive.member(name)
            mask_bytes = archive.member(matches[0])
        except SpansVolumes:
            continue                                  # split archive: skip members that straddle two volumes
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        mask_image = Image.open(io.BytesIO(mask_bytes))
        mask = np.array(mask_image)
        if mask.ndim != 2 or mask.shape != (image.height, image.width):
            raise ValueError(f"Unexpected mask format: {name}, {mask.shape}")
        annotations, omitted = _mask_to_polygons_cv(mask)
        name_out = Path(stem).name
        raw = download.root / subset
        raw.mkdir(exist_ok=True)
        (raw / f"{name_out}.bmp").write_bytes(image_bytes)
        (raw / f"{name_out}_label.bmp").write_bytes(mask_bytes)
        provenance = dict(
            license="CC-BY-4.0",
            url="https://doi.org/10.5281/zenodo.5171712",
            archive_member=name,
            mask_member=matches[0],
            mask_values=[int(v) for v in np.unique(mask)],
            degenerate_contours_omitted=omitted,
            original_mask=str(raw / f"{name_out}_label.bmp"),
            original_contours=[{"id": i, "polygon": list(p.exterior.coords)} for i, p in enumerate(annotations)],
            note="Contours approximate semantic mask boundaries; holes and touching instances remain in the original mask.",
        )
        yield subset.lower(), name_out, image, annotations, provenance
        selected += 1
        if selected == count:
            return
    raise ValueError(f"Only {selected} usable pairs in {subset}")
