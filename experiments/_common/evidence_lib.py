"""Shared helpers for the per-dataset evidence folders (one folder per dataset under experiments/).

Every number written to sample_metadata.json / roundtrip.json is read from the files on disk.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from PIL import Image


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_date(path: Path) -> str:
    """Date the file landed on this machine (file modification time), ISO format."""
    return dt.datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()


def read_image(path: Path):
    """Return (rgb uint8 HxWx3, raster_info) for tif/png/bmp/jpg. raster_info comes from the file itself."""
    info = {"file": path.name, "georeferenced": False, "crs": None, "affine": None, "gsd_m": None}
    try:
        with rasterio.open(path) as ds:
            info.update(size_px=[ds.width, ds.height], bands=ds.count, dtype=ds.dtypes[0])
            t = ds.transform
            if ds.crs and not t.is_identity:
                info.update(georeferenced=True, crs=ds.crs.to_string(), affine=list(t)[:6])
                if ds.crs.is_geographic:
                    lat = (ds.bounds.top + ds.bounds.bottom) / 2
                    info["gsd_m"] = [round(abs(t.a) * 111_320 * math.cos(math.radians(lat)), 4), round(abs(t.e) * 111_320, 4)]
                else:
                    info["gsd_m"] = [round(abs(t.a), 5), round(abs(t.e), 5)]
            arr = ds.read()
        if arr.shape[0] >= 3:
            rgb = np.moveaxis(arr[:3], 0, -1)
            return rgb.astype(np.uint8), info
    except rasterio.errors.RasterioIOError:
        pass
    im = Image.open(path)
    info.update(size_px=list(im.size), bands=len(im.getbands()), dtype="uint8")
    return np.array(im.convert("RGB")), info


def alignment_check(rgb: np.ndarray, mask: np.ndarray, max_shift: int = 8) -> dict:
    """Does the label boundary sit on an image edge? Shift the boundary by -max_shift..+max_shift px
    in x and y and find the shift with the strongest mean image gradient under it.
    best_shift_px == 0 means the labels sit where the image edges are; large values mean misalignment."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    m = (mask > 0).astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    if edge.sum() < 20:
        return {"edge_pixels": int(edge.sum()), "best_shift_px": None, "score_at_0": None, "score_mean_shifted": None}
    scores = {}
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            scores[(dx, dy)] = float(grad[np.roll(np.roll(edge, dy, 0), dx, 1)].mean())
    best = max(scores, key=scores.get)
    far = [v for (dx, dy), v in scores.items() if max(abs(dx), abs(dy)) >= max_shift // 2]
    return {"edge_pixels": int(edge.sum()), "best_shift_px": [int(best[0]), int(best[1])],
            "score_at_0": round(scores[(0, 0)], 2), "score_mean_shifted": round(float(np.mean(far)), 2)}


def roundtrip_check(path: Path, mask: np.ndarray | None, n_points: int = 200) -> dict:
    """pixel -> projected CRS -> WGS84 -> projected CRS -> pixel on label-edge pixels.
    Returns max/mean error in pixels, or the reason it cannot be run."""
    with rasterio.open(path) as ds:
        t, crs = ds.transform, ds.crs
    if crs is None or t.is_identity:
        return {"testable": False, "reason": "no CRS and/or identity affine in the file: pixel to ground mapping is undefined"}
    ys, xs = np.where(mask > 0) if mask is not None and (mask > 0).any() else (np.array([0, 1, 2]), np.array([0, 1, 2]))
    idx = np.linspace(0, len(xs) - 1, min(n_points, len(xs))).astype(int)
    cols, rows = xs[idx].astype(float), ys[idx].astype(float)
    ex, ey = rasterio.transform.xy(t, rows, cols, offset="center")
    lon, lat = warp_transform(crs, "EPSG:4326", ex, ey)
    bx, by = warp_transform("EPSG:4326", crs, lon, lat)
    r2, c2 = rasterio.transform.rowcol(t, bx, by, op=float)
    # rowcol(op=float) gives continuous pixel coordinates; the pixel centre is (x+0.5, y+0.5)
    err = np.hypot(np.array(c2) - (cols + 0.5), np.array(r2) - (rows + 0.5))
    return {"testable": True, "points": int(len(idx)), "crs": crs.to_string(),
            "max_error_px": round(float(err.max()), 6), "mean_error_px": round(float(err.mean()), 6),
            "pass_threshold_px": 1.0, "pass": bool(err.max() < 1.0)}


def overlay_montage(samples, out_png: Path, title: str, dpi: int = 80):
    """samples: list of (rgb, mask_or_polygons, caption). Draws mask contours / polygons on the real image."""
    fig, axes = plt.subplots(1, len(samples), figsize=(5 * len(samples), 5.4))
    axes = np.atleast_1d(axes)
    for ax, (rgb, label, cap) in zip(axes, samples):
        ax.imshow(rgb)
        if isinstance(label, np.ndarray):
            cs, _ = cv2.findContours((label > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                p = c[:, 0, :]
                ax.plot(*np.vstack([p, p[:1]]).T, color="yellow", lw=1.4)
        else:
            for poly in label:
                p = np.array(poly)
                ax.plot(*np.vstack([p, p[:1]]).T, color="yellow", lw=1.4)
        ax.set_title(cap, fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=dpi)
    plt.close(fig)
    return out_png.stat().st_size


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_source_yml(path: Path, d: dict):
    import yaml
    path.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
