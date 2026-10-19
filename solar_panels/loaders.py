"""Dataset loaders: read imagery and annotations from local files or auto-download.

Loaders yield uniform tuples:
    (source_name: str, image_name: str, image: np.ndarray, polygons: list, provenance: dict, crs, transform)

*polygons* is a list of Shapely geometry objects in image pixel coordinates.
*crs* and *transform* are None for chip-local-only datasets.
"""
from __future__ import annotations

import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from shapely.geometry import shape
from shapely.ops import transform as geom_transform

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


# Generic image reader (GeoTIFF via rasterio, otherwise Pillow)
def read_rgb(path: Path):
    """Read GeoTIFF with rasterio (preserves CRS + affine), or plain image via Pillow.

    Returns (array[HxWx3 uint8], crs:str|None, affine|None).
    Raises ValueError for a GeoTIFF that lacks georeferencing.
    """
    try:
        import rasterio

        with rasterio.open(path) as ds:
            if ds.count >= 3:
                a = np.stack([ds.read(i) for i in (1, 2, 3)], axis=-1)
            else:
                a = np.repeat(ds.read(1)[..., None], 3, axis=-1)
            if a.dtype != np.uint8:
                raise ValueError(f"{path}: RGB bands are {a.dtype}; explicit scaling needed")
            crs = str(ds.crs) if ds.crs else None
            transform = ds.transform if ds.crs else None
            return a, crs, transform
    except ImportError:
        if path.suffix.lower() in {".tif", ".tiff"}:
            raise ValueError(
                f"rasterio is unavailable; cannot safely read GeoTIFF: {path}"
            )
        return np.array(Image.open(path).convert("RGB")), None, None
    except Exception as e:
        # Only use Pillow for ordinary images, not broken GeoTIFFs.
        if path.suffix.lower() in {".tif", ".tiff"}:
            raise ValueError(f"GeoTIFF could not be read safely: {path}: {e}") from e
        return np.array(Image.open(path).convert("RGB")), None, None


# Bradbury / Duke (Figshare)
def read_bradbury_local(images_dir: Path, annotations: Path, limit: int):
    """Match Bradbury GeoJSON feature.properties.image_name to local georeferenced USGS TIFFs.

    GeoJSON geometry is geographic (EPSG:4326); reprojected into each image CRS and
    inverted to pixel coordinates. Raises ValueError for missing georeferencing.
    Raises ImportError (with message) if rasterio is unavailable.
    """
    try:
        import rasterio  # noqa: F401 — just check availability
        from rasterio.warp import transform_geom
    except ImportError as exc:
        raise ImportError(
            "rasterio is required to read Bradbury GeoTIFF imagery. "
            "Install it or use --auto mode."
        ) from exc

    data = json.loads(Path(annotations).read_text(encoding="utf-8"))
    if data.get("type") != "FeatureCollection":
        raise ValueError("Expected Bradbury SolarArrayPolygons.geojson FeatureCollection")
    groups: dict[str, list] = defaultdict(list)
    for f in data["features"]:
        p = f.get("properties") or {}
        name = p.get("image_name") or p.get("ImageName")
        if name:
            groups[Path(str(name)).name.lower()].append(f)
    if not groups:
        raise ValueError("No image_name properties. Inspect the Bradbury annotation schema.")
    imgs = sorted(p for p in Path(images_dir).rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})
    count = 0
    for p in imgs:
        keys = [p.name.lower(), p.stem.lower(), p.stem.lower() + ".tif"]
        features = next((groups[k] for k in keys if k in groups), None)
        if not features:
            continue
        arr, crs, aff = read_rgb(p)
        if not crs or aff is None:
            raise ValueError(f"Bradbury image is missing CRS/affine transform: {p}")
        inv = ~aff
        polygons = []
        for f in features:
            geom = f.get("geometry")
            if not geom:
                continue
            src = f.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
            proj = shape(transform_geom(src, crs, geom))
            pix = geom_transform(
                lambda xx, yy, z=None: (inv.a * xx + inv.b * yy + inv.c, inv.d * xx + inv.e * yy + inv.f),
                proj,
            )
            if not pix.is_empty and pix.is_valid and pix.area > 0:
                polygons.append(pix)
        provenance = dict(
            source="bradbury",
            image_path=str(p),
            crs=crs,
            license="CC0-1.0",
            url="https://doi.org/10.6084/m9.figshare.3385780",
        )
        yield "bradbury", p.name, arr, polygons, provenance, crs, aff
        count += 1
        if count >= limit:
            return


# Jiang PV01 / PV03 (Zenodo)
def _jiang_pairs(files):
    names = {Path(f).stem.lower(): f for f in files if Path(f).suffix.lower() in IMAGE_SUFFIXES}
    out = []
    for f in sorted(files):
        p = Path(f)
        if p.suffix.lower() not in IMAGE_SUFFIXES or p.stem.lower().endswith("_label"):
            continue
        mate = names.get(p.stem.lower() + "_label")
        if mate:
            out.append((f, mate))
    return out


def read_jiang_local(source: Path, limit: int, subset: str = "PV01"):
    """Read paired Jiang *_label.bmp masks from a directory or a self-contained ZIP.

    PV03 split volumes (PV03.z01.. PV03.zip) cannot be loaded as a normal ZIP;
    extract matching BMP pairs first and pass the folder.
    """
    source = Path(source)
    if source.is_dir():
        files = [p for p in source.rglob("*") if p.is_file()]
        pairs = _jiang_pairs(files)
        for image, mask in pairs[:limit]:
            arr = np.asarray(Image.open(image).convert("RGB"))
            m = np.asarray(Image.open(mask))
            if m.ndim == 3:
                m = np.any(m[..., :3] != 0, axis=-1).astype("uint8")
            if arr.shape[:2] != m.shape[:2]:
                raise ValueError(f"Shape mismatch: {image} vs {mask}")
            prov = dict(
                source=subset.lower(),
                image_path=str(image),
                license="CC-BY-4.0",
                url="https://doi.org/10.5281/zenodo.5171712",
            )
            yield subset.lower(), Path(image).name, arr, _mask_to_polygons(m), prov, None, None
    elif source.suffix.lower() == ".zip":
        with ZipFile(source) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            pairs = _jiang_pairs(names)
            for image, mask in pairs[:limit]:
                arr = np.asarray(Image.open(io.BytesIO(z.read(image))).convert("RGB"))
                m = np.asarray(Image.open(io.BytesIO(z.read(mask))))
                if m.ndim == 3:
                    m = np.any(m[..., :3] != 0, axis=-1).astype("uint8")
                if arr.shape[:2] != m.shape[:2]:
                    raise ValueError(f"Shape mismatch: {image} vs {mask}")
                prov = dict(
                    source=subset.lower(),
                    image_path=image,
                    license="CC-BY-4.0",
                    url="https://doi.org/10.5281/zenodo.5171712",
                )
                yield subset.lower(), image, arr, _mask_to_polygons(m), prov, None, None
    else:
        raise ValueError("Jiang source must be an extracted directory or a normal complete ZIP (PV01.zip).")


def _mask_to_polygons(mask: np.ndarray):
    """Convert a binary mask to a list of Shapely polygons via connected components.

    Uses rasterio.features.shapes when available (produces clean geometry). Falls
    back to a pure scipy+PIL contour approach so the loaders work even when
    rasterio's native GDAL binaries are unavailable (e.g. locked-down Windows).
    """
    from scipy.ndimage import label as cc_label
    from shapely.geometry import shape

    foreground = mask != 0
    labeled, n = cc_label(foreground, structure=np.ones((3, 3), dtype=np.uint8))
    polygons = []
    try:
        from rasterio.features import shapes as rio_shapes
        for i in range(1, n + 1):
            obj = (labeled == i).astype("uint8")
            for geom, val in rio_shapes(obj, mask=obj.astype(bool)):
                if val:
                    g = shape(geom)
                    if g.is_valid and g.area > 0:
                        polygons.append(g)
    except ImportError:
        # Fallback without rasterio — use scipy + shapely polygons from contours.
        from shapely.geometry import Polygon as ShapelyPolygon
        for i in range(1, n + 1):
            ys, xs = np.where(labeled == i)
            if len(xs) < 3:
                continue
            xmin, xmax = xs.min(), xs.max()
            ymin, ymax = ys.min(), ys.max()
            # Build a rectangle around each component as a conservative fallback.
            polygons.append(ShapelyPolygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]))
    return polygons


# Queens NYC (Zenodo — local)
def read_queens_local(data_dir: Path, limit: int):
    """Read Queens NYC orthophoto tiles + polygon labels from a local folder.

    Expected layout:
      data_dir/images/*.tif   (georeferenced orthophoto tiles)
      data_dir/labels.geojson  (PV polygon labels in geographic coordinates)
    OR
      data_dir/masks/*.png    (binary PV masks)
      data_dir/images/*.tif
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / "images"
    labels_file = data_dir / "labels.geojson"
    masks_dir = data_dir / "masks"

    img_files = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )
    if not img_files:
        raise ValueError(f"No images found under {images_dir}")

    if labels_file.exists():
        import rasterio
        from rasterio.warp import transform_geom

        data = json.loads(labels_file.read_text(encoding="utf-8"))
        groups: dict[str, list] = defaultdict(list)
        for f in data.get("features", []):
            props = f.get("properties") or {}
            name = props.get("image_name") or props.get("tile") or props.get("file")
            if name:
                groups[Path(str(name)).stem.lower()].append(f)
        count = 0
        for p in img_files:
            features = groups.get(p.stem.lower())
            if not features:
                continue
            arr, crs, aff = read_rgb(p)
            if not crs or aff is None:
                raise ValueError(f"Queens tile missing CRS/affine: {p}")
            inv = ~aff
            polygons = []
            for f in features:
                geom = f.get("geometry")
                if not geom:
                    continue
                src = f.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
                proj = shape(transform_geom(src, crs, geom))
                pix = geom_transform(
                    lambda xx, yy, z=None: (inv.a * xx + inv.b * yy + inv.c, inv.d * xx + inv.e * yy + inv.f),
                    proj,
                )
                if not pix.is_empty and pix.is_valid and pix.area > 0:
                    polygons.append(pix)
            prov = dict(
                source="queens",
                image_path=str(p),
                crs=crs,
                license="CC-BY-4.0 (labels); verify orthoimagery rights",
                url="https://doi.org/10.5281/zenodo.15084216",
            )
            yield "queens", p.name, arr, polygons, prov, crs, aff
            count += 1
            if count >= limit:
                return
    elif masks_dir.exists():
        mask_files = sorted(p for p in masks_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".png")
        count = 0
        for p in img_files:
            stem = p.stem
            mask_path = next((m for m in mask_files if m.stem == stem), None)
            if not mask_path:
                continue
            arr, crs, aff = read_rgb(p)
            m = np.asarray(Image.open(mask_path).convert("L"))
            if arr.shape[:2] != m.shape[:2]:
                raise ValueError(f"Queens shape mismatch: {p} vs {mask_path}")
            prov = dict(
                source="queens",
                image_path=str(p),
                crs=crs,
                license="CC-BY-4.0 (labels); verify orthoimagery rights",
                url="https://doi.org/10.5281/zenodo.15084216",
            )
            yield "queens", p.name, arr, _mask_to_polygons(m), prov, crs, aff
            count += 1
            if count >= limit:
                return
    else:
        raise ValueError(
            f"Queens loader needs {labels_file} or {masks_dir} with paired PNG masks"
        )


# BDAPPV IGN (local — DO NOT include the Google campaign)
def read_bdappv_ign_local(data_dir: Path, limit: int, campaign: str = "ign"):
    """Read BDAPPV IGN paired RGB + mask images.

    Expects:
      data_dir/ign/images/*.png   (RGB imagery)
      data_dir/ign/masks/*.png    (binary PV masks)

    The Google campaign is EXCLUDED by project policy.
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / campaign / "images"
    masks_dir = data_dir / campaign / "masks"
    if not images_dir.exists():
        images_dir = data_dir / "images"
        masks_dir = data_dir / "masks"
    img_files = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not img_files:
        raise ValueError(f"No BDAPPV images found under {images_dir}")
    count = 0
    for p in img_files:
        mask_path = masks_dir / f"{p.stem}.png"
        if not mask_path.exists():
            mask_path = masks_dir / f"{p.stem.replace('_img', '_mask')}.png"
            if not mask_path.exists():
                continue
        arr = np.asarray(Image.open(p).convert("RGB"))
        m = np.asarray(Image.open(mask_path).convert("L"))
        if arr.shape[:2] != m.shape[:2]:
            raise ValueError(f"BDAPPV shape mismatch: {p} vs {mask_path}")
        prov = dict(
            source="bdappv_ign",
            image_path=str(p),
            license="IGN Etalab OL 2.0; masks CC-BY-4.0; Google campaign EXCLUDED",
            url="https://huggingface.co/datasets/gabrielkasmi/bdappv",
        )
        yield "bdappv_ign", p.name, arr, _mask_to_polygons(m), prov, None, None
        count += 1
        if count >= limit:
            return


# KakumaAerial (local — conditional)
def read_kakuma_local(data_dir: Path, limit: int):
    """Read KakumaAerial imagery + masks from a local folder.

    GSD must be verified per scene. Expects:
      data_dir/images/*.tif
      data_dir/masks/*.png   OR   data_dir/labels.geojson
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / "images"
    masks_dir = data_dir / "masks"
    labels_file = data_dir / "labels.geojson"

    img_files = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )
    if not img_files:
        raise ValueError(f"No KakumaAerial images found under {images_dir}")
    if masks_dir.exists():
        mask_files = sorted(p for p in masks_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".png")
        count = 0
        for p in img_files:
            mask_path = next((m for m in mask_files if m.stem == p.stem), None)
            if not mask_path:
                continue
            arr, crs, aff = read_rgb(p)
            m = np.asarray(Image.open(mask_path).convert("L"))
            prov = dict(
                source="kakuma",
                image_path=str(p),
                crs=crs,
                license="Confirm OAM imagery + OSM-derived annotation rights",
                url="https://openaccess.thecvf.com/content/WACV2025W/GeoCV/html/Gupta_Mapping_Refugee_Camps_with_AI_A_Benchmark_Dataset_and_Baseline_WACVW_2025_paper.html",
            )
            yield "kakuma", p.name, arr, _mask_to_polygons(m), prov, crs, aff
            count += 1
            if count >= limit:
                return
    elif labels_file.exists():
        import rasterio
        from rasterio.warp import transform_geom

        data = json.loads(labels_file.read_text(encoding="utf-8"))
        groups: dict[str, list] = defaultdict(list)
        for f in data.get("features", []):
            props = f.get("properties") or {}
            name = props.get("image_name") or props.get("tile") or props.get("file")
            if name:
                groups[Path(str(name)).stem.lower()].append(f)
        count = 0
        for p in img_files:
            features = groups.get(p.stem.lower(), [])
            if not features:
                continue
            arr, crs, aff = read_rgb(p)
            if not crs or aff is None:
                raise ValueError(f"Kakuma tile missing CRS/affine: {p}")
            inv = ~aff
            polygons = []
            for f in features:
                geom = f.get("geometry")
                if not geom:
                    continue
                src = f.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
                proj = shape(transform_geom(src, crs, geom))
                pix = geom_transform(
                    lambda xx, yy, z=None: (inv.a * xx + inv.b * yy + inv.c, inv.d * xx + inv.e * yy + inv.f),
                    proj,
                )
                if not pix.is_empty and pix.is_valid and pix.area > 0:
                    polygons.append(pix)
            prov = dict(
                source="kakuma",
                image_path=str(p),
                crs=crs,
                license="Confirm OAM imagery + OSM-derived annotation rights",
                url="https://openaccess.thecvf.com/content/WACV2025W/GeoCV/html/Gupta_Mapping_Refugee_Camps_with_AI_A_Benchmark_Dataset_and_Baseline_WACVW_2025_paper.html",
            )
            yield "kakuma", p.name, arr, polygons, prov, crs, aff
            count += 1
            if count >= limit:
                return
    else:
        raise ValueError(f"Kakuma loader needs {masks_dir} or {labels_file}")
