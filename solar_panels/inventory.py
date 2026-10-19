"""Inventory and analyze raw data files under a directory.

Identifies solar panel dataset files by extension and known filename patterns,
reads metadata (image size, mask values, GeoJSON feature counts), and returns
a summary table. Works without rasterio (falls back to PIL for TIFF dimensions).

Usage:
    from solar_panels.inventory import scan_raw
    scan_raw('data/raw')                       # returns list of file dicts
    scan_raw('../Hotosom solar panels/data/raw')  # scan another folder
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


# Known dataset slugs and their expected file patterns
DATASET_PATTERNS = {
    "bradbury": {
        "geojson": ["SolarArrayPolygons.json", "SolarArrayPolygons.geojson"],
        "tiff": [".tif", ".tiff"],
        "metadata": ["bradbury-metadata.json", "fresno-metadata.json", "3385780.json", "3385828.json"],
    },
    "jiang_pv01": {"bmp": [".bmp"], "dir": ["PV01"]},
    "jiang_pv03": {"bmp": [".bmp"], "dir": ["PV03"]},
    "queens": {"dir": ["queens"]},
    "bdappv_ign": {"dir": ["bdappv", "ign"]},
    "kakuma": {"dir": ["kakuma"]},
    "zenodo": {"metadata": ["zenodo.json"]},
}


def _classify_file(path: Path) -> tuple[str, str]:
    """Return (dataset_slug, file_kind) for a path, or ('unknown', ext)."""
    name = path.name.lower()
    parent = path.parent.name.lower()
    stem = path.stem.lower()

    # Metadata JSONs (Figshare / Zenodo)
    if name in {"bradbury-metadata.json", "fresno-metadata.json", "3385780.json", "3385828.json"}:
        return "bradbury", "metadata"
    if name == "zenodo.json":
        return "jiang", "metadata"

    # Bradbury annotation
    if name in {"solararraypolygons.json", "solararraypolygons.geojson"}:
        return "bradbury", "annotations"

    # Jiang BMPs
    if name.endswith(".bmp"):
        if "_label" in stem:
            return "jiang", "mask"
        return "jiang", "image"

    # GeoTIFFs
    if name.endswith((".tif", ".tiff")):
        return "bradbury", "image"

    # PNG masks / images
    if name.endswith(".png"):
        return "unknown", "image_or_mask"

    # Hash-named cache files (Figshare/Zenodo downloads)
    if len(stem) == 64 and all(c in "0123456789abcdef" for c in stem):
        return "cache", "downloaded"

    return "unknown", path.suffix or "noext"


def _read_image_info(path: Path) -> dict:
    """Read basic image info: size, mode, dtype. Works for BMP, PNG, TIFF."""
    try:
        with Image.open(path) as img:
            info = {
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "format": img.format,
            }
            if img.mode == "L":
                arr = np.array(img)
                info["unique_values"] = sorted(set(arr.flatten()))[:20]
            return info
    except Exception as e:
        return {"error": str(e)}


def _read_geojson_info(path: Path) -> dict:
    """Count features and image_name references in a GeoJSON annotation file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        features = data.get("features", [])
        image_names = set()
        for f in features:
            props = f.get("properties") or {}
            n = props.get("image_name") or props.get("ImageName")
            if n:
                image_names.add(str(n))
        return {
            "type": data.get("type", "?"),
            "feature_count": len(features),
            "image_names": sorted(image_names)[:10],
            "image_name_count": len(image_names),
        }
    except Exception as e:
        return {"error": str(e)}


def _read_metadata_json(path: Path) -> dict:
    """Summarize a Figshare/Zenodo metadata JSON file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = {"keys": list(data.keys())[:10]}
        if "files" in data:
            files = data["files"]
            summary["file_count"] = len(files)
            total_size = sum(f.get("size", 0) for f in files)
            summary["total_size_mb"] = round(total_size / 1e6, 1)
            if files:
                summary["sample_files"] = [
                    {"name": f.get("name", f.get("key", "?")), "size_mb": round(f.get("size", 0) / 1e6, 2)}
                    for f in files[:5]
                ]
        return summary
    except Exception as e:
        return {"error": str(e)}


def scan_raw(root: str | Path) -> list[dict]:
    """Scan a directory for solar panel dataset files and return a summary list.

    Each entry has: path, dataset, kind, size_bytes, and format-specific info.
    """
    root = Path(root)
    if not root.exists():
        return []

    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == ".gitkeep":
            continue
        dataset, kind = _classify_file(path)
        entry = {
            "path": str(path.relative_to(root)),
            "name": path.name,
            "dataset": dataset,
            "kind": kind,
            "size_bytes": path.stat().st_size,
            "size_mb": round(path.stat().st_size / 1e6, 2),
        }

        # Add format-specific info
        if kind == "image" and path.suffix.lower() in (".bmp", ".png", ".tif", ".tiff"):
            entry["image_info"] = _read_image_info(path)
        elif kind == "mask":
            entry["image_info"] = _read_image_info(path)
        elif kind == "annotations":
            entry["geojson_info"] = _read_geojson_info(path)
        elif kind == "metadata":
            entry["metadata_info"] = _read_metadata_json(path)

        entries.append(entry)

    return entries


def summarize(entries: list[dict]) -> dict:
    """Aggregate scan entries into a per-dataset summary."""
    by_ds: dict[str, dict] = {}
    for e in entries:
        ds = e["dataset"]
        if ds not in by_ds:
            by_ds[ds] = {
                "files": 0,
                "total_mb": 0,
                "kinds": {},
                "images": 0,
                "masks": 0,
                "annotations": 0,
                "metadata": 0,
            }
        s = by_ds[ds]
        s["files"] += 1
        s["total_mb"] += e["size_mb"]
        s["kinds"][e["kind"]] = s["kinds"].get(e["kind"], 0) + 1
        if e["kind"] == "image":
            s["images"] += 1
        elif e["kind"] == "mask":
            s["masks"] += 1
        elif e["kind"] == "annotations":
            s["annotations"] += 1
        elif e["kind"] == "metadata":
            s["metadata"] += 1
    for s in by_ds.values():
        s["total_mb"] = round(s["total_mb"], 1)
    return by_ds


def print_summary(entries: list[dict]) -> None:
    """Print a human-readable summary of the raw data inventory."""
    summary = summarize(entries)
    print(f"{'Dataset':<14} {'Files':>6} {'Images':>7} {'Masks':>6} {'Annot':>6} {'Meta':>5} {'MB':>8}")
    print("-" * 58)
    for ds in sorted(summary.keys()):
        s = summary[ds]
        print(f"{ds:<14} {s['files']:>6} {s['images']:>7} {s['masks']:>6} "
              f"{s['annotations']:>6} {s['metadata']:>5} {s['total_mb']:>8.1f}")
    print()
    print(f"Total: {len(entries)} files, {sum(e['size_mb'] for e in entries):.1f} MB")
