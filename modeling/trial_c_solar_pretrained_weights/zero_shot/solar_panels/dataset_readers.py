"""Readers that turn each local solar dataset into (name, rgb, polygons, gsd_m, frame) records.

Used by the similarity notebook and by the external-weights evaluation, so both look at the same
images and labels. Polygons are in the pixel space of the returned image; `frame` is (width, height).
`gsd_m` is None when the source has no georeferencing (the caller then uses the published GSD).

Config dicts carry `root` (folder of the dataset); see DATASETS in the notebooks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.crs import CRS
from shapely.geometry import box as sbox, shape


def even_sample(items, n):
    if len(items) <= n:
        return list(items)
    return [items[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(items) - 1, n)})]


def chip_gsd_m(meta: dict):
    """GSD in metres from a chip's raster transform; the CRS unit matters (EPSG:6539 is US survey feet)."""
    t = meta.get("chip_transform") or meta.get("source_transform")
    if t and meta.get("crs"):
        return abs(t[0]) * CRS.from_string(meta["crs"]).linear_units_factor[1]
    return None


def mask_to_geoms(mask):
    import cv2

    out = []
    for c in cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        pts = c[:, 0, :]
        if len(pts) >= 3:
            g = shape({"type": "Polygon", "coordinates": [pts.tolist()]})
            if g.is_valid and g.area >= 4:
                out.append(g)
    return out


def read_chips_dir(cfg, limit):
    """Chips from `python -m solar_panels prepare`: images/, polygons/, metadata/."""
    root = Path(cfg["root"])
    for mf in even_sample(sorted((root / "metadata").glob("*.json")), 2 * limit):
        stem = mf.stem
        meta = json.loads(mf.read_text(encoding="utf-8"))
        gj = root / "polygons" / f"{stem}.geojson"
        geoms = [shape(f["geometry"]) for f in json.loads(gj.read_text(encoding="utf-8"))["features"]] if gj.exists() else []
        img = next((p for p in (root / "images").glob(stem + ".*")), None)
        yield stem, (np.asarray(Image.open(img).convert("RGB")) if img else None), geoms, chip_gsd_m(meta), (256, 256)


def read_kakuma(cfg, limit):
    """KakumaAerial pre-chipped 4-band tiles; mask value 3 is solar."""
    import rasterio

    root = Path(cfg["root"])
    files = sorted((root / "images").glob("*.tif"))
    flags = [(np.asarray(Image.open(root / "masks" / p.name)) == 3).any() for p in files]
    pos = [p for p, f in zip(files, flags) if f]
    neg = [p for p, f in zip(files, flags) if not f]
    for p in even_sample(pos, limit) + even_sample(neg, limit // 6):
        with rasterio.open(p) as r:
            rgb = np.moveaxis(r.read([1, 2, 3]), 0, -1)
            gsd = float(r.res[0]) * CRS.from_user_input(r.crs).linear_units_factor[1]
        yield p.stem, rgb, mask_to_geoms(np.asarray(Image.open(root / "masks" / p.name)) == 3), gsd, (256, 256)


def read_bdappv(cfg, limit):
    """BDAPPV IGN 400x400 tiles, centre-cropped to a 256 px chip; masks are noisy 0..255."""
    root = Path(cfg["root"])
    for p in even_sample(sorted((root / "images").glob("*.png")), limit):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        m = np.asarray(Image.open(root / "masks" / p.name).convert("L")) > 127
        y0, x0 = (rgb.shape[0] - 256) // 2, (rgb.shape[1] - 256) // 2
        yield p.stem, rgb[y0:y0 + 256, x0:x0 + 256], mask_to_geoms(m[y0:y0 + 256, x0:x0 + 256]), None, (256, 256)


def read_yolo(cfg, limit):
    """YOLO folder (images/{train,val,test}, labels/...): boxes become rectangles.

    `cfg["splits"]` limits which splits are read; use ("test",) when scoring models trained on this data.
    """
    root = Path(cfg["root"])
    pos, neg = [], []
    for split in cfg.get("splits", ("train", "val", "test")):
        for lf in sorted((root / "labels" / split).glob("*.txt")):
            (pos if lf.read_text().strip() else neg).append((split, lf))
    for split, lf in even_sample(pos, limit) + even_sample(neg, limit // 6):
        img = next((root / "images" / split).glob(lf.stem + ".*"))
        rgb = np.asarray(Image.open(img).convert("RGB"))
        H, W = rgb.shape[:2]
        geoms = []
        for line in lf.read_text().split("\n"):
            if line.strip():
                _, xc, yc, w, h = map(float, line.split()[:5])
                geoms.append(sbox((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
        yield f"{split}/{lf.stem}", rgb, geoms, None, (W, H)


def read_jiang(cfg, limit):
    """Full source images (PV01 256 px, PV03 1024 px) so large arrays are not cut by chips."""
    root = Path(cfg["root"])
    for p in even_sample(sorted(q for q in root.glob("*.bmp") if not q.stem.endswith("_label")), limit):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        m = np.asarray(Image.open(root / f"{p.stem}_label.bmp")) > 0
        yield p.stem, rgb, mask_to_geoms(m), None, (rgb.shape[1], rgb.shape[0])


READERS = {"chips": read_chips_dir, "kakuma": read_kakuma, "bdappv": read_bdappv, "yolo": read_yolo, "jiang": read_jiang}


# Local datasets compared against the OAM Freetown reference. Roots are relative to the repo root.
DATASETS = {
    "oam_freetown": dict(kind="yolo", root="data/yolo_freetown", label="OAM Freetown (HOT, z21)", unit="box (from polygon)", gsd_published=0.0738),
    "oam_freetown_test": dict(kind="yolo", root="data/yolo_freetown", splits=("test",), label="OAM Freetown, test split only", unit="box (from polygon)", gsd_published=0.0738),
    "kakuma": dict(kind="kakuma", root="data/raw/kakuma", label="KakumaAerial (OAM, Kenya)", unit="mask component", gsd_published=0.05),
    "bradbury": dict(kind="chips", root="outputs/real_run_bq/bradbury", label="Bradbury (CA, USGS aerial)", unit="array footprint", gsd_published=0.30),
    "queens": dict(kind="chips", root="outputs/real_run_bq/queens", label="Queens NYC (orthophoto)", unit="panel polygon", gsd_published=0.1524),
    "pv4ger": dict(kind="chips", root="outputs/real_run_pv4ger/pv4ger", label="PV4GER (NRW Germany)", unit="mask component", gsd_published=0.10),
    "bdappv": dict(kind="bdappv", root="data/raw/bdappv_ign", label="BDAPPV IGN (France)", unit="mask component", gsd_published=0.20),
    "pv01": dict(kind="jiang", root="data/raw/PV01", label="Jiang PV01 (UAV, rooftop)", unit="mask component", gsd_published=0.10),
    "pv03": dict(kind="jiang", root="data/raw/PV03", label="Jiang PV03 (aerial, ground)", unit="mask component", gsd_published=0.30),
}
