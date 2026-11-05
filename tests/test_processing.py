"""Tests for core chip processing and dataset loaders.

These tests use synthetic imagery only; no source dataset files are required.
Run with: python -m pytest -q
"""
import io
import json
import numpy as np
import pytest
from pathlib import Path
from PIL import Image
from shapely.geometry import box, Polygon

# Skip tests that require rasterio's native GDAL DLLs if they are blocked.
rasterio_available = True
try:
    import rasterio  # noqa: F401
    rasterio_available = True
except (ImportError, OSError):
    rasterio_available = False

requires_rasterio = pytest.mark.skipif(
    not rasterio_available,
    reason="rasterio GDAL DLLs unavailable on this machine (Application Control policy)"
)


# Core: chip_image
def test_yolo_detection_labels(tmp_path):
    """Detection labels must have 4 normalized values all in [0,1]."""
    from solar_panels.core import chip_image

    img = np.zeros((512, 512, 3), dtype=np.uint8)
    geom = [box(230, 230, 280, 280)]
    result = chip_image(img, geom, tmp_path / "out", "test", max_chips=4)
    assert result["chips"] == 4
    assert result["objects"] == 4
    labels = sorted((tmp_path / "out" / "labels").glob("*.txt"))
    assert len(labels) == 4
    for p in labels:
        lines = p.read_text().strip().splitlines()
        assert len(lines) == 1
        parts = lines[0].split()
        assert parts[0] == "0"
        vals = list(map(float, parts[1:]))
        assert len(vals) == 4
        assert all(0 <= v <= 1 for v in vals)


def test_yolo_segmentation_labels(tmp_path):
    """Segmentation labels must have an even number of normalized vertex pairs."""
    from solar_panels.core import chip_image

    img = np.zeros((512, 512, 3), dtype=np.uint8)
    # Use a non-rectangular polygon to ensure a real exterior ring is generated.
    poly = Polygon([(240, 240), (270, 230), (280, 260), (250, 275)])
    result = chip_image(img, [poly], tmp_path / "out", "seg_test", max_chips=2)
    assert result["chips"] >= 1
    seg_labels = sorted((tmp_path / "out" / "labels_seg").glob("*.txt"))
    assert len(seg_labels) >= 1
    for p in seg_labels:
        for line in p.read_text().strip().splitlines():
            parts = line.split()
            assert parts[0] == "0"
            vals = list(map(float, parts[1:]))
            assert len(vals) >= 6, "Need at least 3 vertex pairs"
            assert len(vals) % 2 == 0, "Even number of coordinates expected"
            assert all(0 <= v <= 1 for v in vals)


def test_semantic_masks(tmp_path):
    """Semantic mask pixels must only be 0, 1, or 255."""
    from solar_panels.core import chip_image

    img = np.zeros((512, 512, 3), dtype=np.uint8)
    geom = [box(100, 100, 200, 200)]
    chip_image(img, geom, tmp_path / "out", "mask_test", max_chips=2)
    masks = sorted((tmp_path / "out" / "masks").glob("*.png"))
    assert len(masks) >= 1
    for p in masks:
        unique = set(np.array(Image.open(p)).flatten())
        assert unique.issubset({0, 1, 255}), f"Unexpected mask values: {unique}"


def test_overlays_created(tmp_path):
    """An overlay PNG must be written for every chip."""
    from solar_panels.core import chip_image

    img = np.zeros((512, 512, 3), dtype=np.uint8)
    geom = [box(230, 230, 280, 280)]
    result = chip_image(img, geom, tmp_path / "out", "overlay_test", max_chips=4)
    overlays = list((tmp_path / "out" / "overlays").glob("*.png"))
    assert len(overlays) == result["chips"]


def test_small_image_skipped(tmp_path):
    """Images smaller than 256 px must be skipped gracefully."""
    from solar_panels.core import chip_image

    img = np.zeros((128, 128, 3), dtype=np.uint8)
    result = chip_image(img, [box(10, 10, 50, 50)], tmp_path / "out", "small")
    assert result["chips"] == 0
    assert any("smaller" in i for i in result["issues"])


def test_geojson_polygons_written(tmp_path):
    """A FeatureCollection GeoJSON must be written for every chip."""
    from solar_panels.core import chip_image

    img = np.zeros((512, 512, 3), dtype=np.uint8)
    geom = [box(50, 50, 150, 150)]
    result = chip_image(img, geom, tmp_path / "out", "poly_test", max_chips=2)
    polygons = list((tmp_path / "out" / "polygons").glob("*.geojson"))
    assert len(polygons) == result["chips"]
    for p in polygons:
        obj = json.loads(p.read_text())
        assert obj["type"] == "FeatureCollection"


@requires_rasterio
def test_metadata_chip_transform(tmp_path):
    """Chips from georeferenced sources must include chip_transform in metadata."""
    import rasterio
    from rasterio.transform import from_origin
    from solar_panels.core import chip_image

    arr = np.zeros((512, 512, 3), dtype=np.uint8)
    tf = from_origin(-120.0, 36.0, 0.00001, 0.00001)
    geom = [box(100, 100, 200, 200)]
    chip_image(arr, geom, tmp_path / "out", "geo_test", crs="EPSG:4326", transform=tf, max_chips=1)
    metas = list((tmp_path / "out" / "metadata").glob("*.json"))
    assert len(metas) >= 1
    m = json.loads(metas[0].read_text())
    assert m["crs"] == "EPSG:4326"
    assert "chip_transform" in m


# Loaders: Jiang local
def test_jiang_directory_loader(tmp_path):
    """read_jiang_local must return one generator item from a paired directory."""
    from solar_panels.loaders import read_jiang_local

    root = tmp_path / "PV01"
    root.mkdir()
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[20:40, 30:50] = 1
    Image.fromarray(rgb).save(root / "PV01_123_456.bmp")
    Image.fromarray(mask).save(root / "PV01_123_456_label.bmp")

    pairs = list(read_jiang_local(root, 1, "PV01"))
    assert len(pairs) == 1
    _, name, arr, polygons, prov, crs, transform = pairs[0]
    assert arr.shape == (256, 256, 3)
    assert len(polygons) == 1
    assert crs is None


def test_jiang_zip_loader(tmp_path):
    """read_jiang_local must handle a standard self-contained ZIP."""
    from zipfile import ZipFile
    from solar_panels.loaders import read_jiang_local

    rgb = Image.fromarray(np.zeros((256, 256, 3), dtype="uint8"))
    msk = Image.fromarray(np.pad(np.ones((5, 5), dtype="uint8"), ((0, 251), (0, 251))))
    zip_path = tmp_path / "PV01.zip"
    with ZipFile(zip_path, "w") as z:
        for fname, im in [("PV01_123_456.bmp", rgb), ("PV01_123_456_label.bmp", msk)]:
            buf = io.BytesIO()
            im.save(buf, format="BMP")
            z.writestr(fname, buf.getvalue())

    pairs = list(read_jiang_local(zip_path, 2, "PV01"))
    assert len(pairs) == 1


def test_jiang_mask_to_polygons_bounds(tmp_path):
    """Polygon bounds from a mask region must match the nonzero pixel extent."""
    from solar_panels.loaders import read_jiang_local

    root = tmp_path / "PV01b"
    root.mkdir()
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[20:40, 30:50] = 1
    Image.fromarray(rgb).save(root / "PV01_200_300.bmp")
    Image.fromarray(mask).save(root / "PV01_200_300_label.bmp")

    pairs = list(read_jiang_local(root, 1, "PV01"))
    polygons = pairs[0][3]
    assert len(polygons) == 1
    xmin, ymin, xmax, ymax = polygons[0].bounds
    # rasterio fallback gives the axis-aligned bounding box of the component;
    # exact contour bounds are looser (up to ±1 px).
    assert int(xmin) >= 29 and int(xmax) <= 51
    assert int(ymin) >= 19 and int(ymax) <= 41


# Loaders: Bradbury (requires rasterio + real CRS)
@requires_rasterio
@requires_rasterio
def test_kakuma_mismatched_mask_is_rejected(tmp_path):
    """A Kakuma mask whose size differs from its image must raise, like the other paired-mask loaders."""
    from solar_panels.loaders import read_kakuma_local

    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(np.zeros((300, 300, 3), dtype=np.uint8)).save(tmp_path / "images" / "a.tif")
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:40, 10:40] = 255
    Image.fromarray(mask).save(tmp_path / "masks" / "a.png")

    with pytest.raises(ValueError, match="shape mismatch"):
        list(read_kakuma_local(tmp_path, limit=1))


@requires_rasterio
def test_kakuma_matching_mask_yields_polygons(tmp_path):
    from solar_panels.loaders import read_kakuma_local

    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(np.zeros((300, 300, 3), dtype=np.uint8)).save(tmp_path / "images" / "a.tif")
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[10:40, 10:40] = 255
    Image.fromarray(mask).save(tmp_path / "masks" / "a.png")

    rows = list(read_kakuma_local(tmp_path, limit=1))
    assert len(rows) == 1 and len(rows[0][3]) == 1


def test_bradbury_geojson_reprojection(tmp_path):
    """Bradbury loader must reproject geographic polygons to pixel coordinates."""
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import Polygon, mapping

    root = tmp_path / "bradbury"
    (root / "images").mkdir(parents=True)
    tif = root / "images" / "sample.tif"
    tf = from_origin(-120.0, 36.0, 0.00001, 0.00001)
    with rasterio.open(
        tif, "w", driver="GTiff", width=512, height=512, count=3,
        dtype="uint8", crs="EPSG:4326", transform=tf
    ) as ds:
        ds.write(np.zeros((3, 512, 512), dtype=np.uint8))

    # Create a polygon in geographic (lat/lon) coordinates.
    geo_poly = Polygon([tf * (20, 20), tf * (40, 20), tf * (40, 40), tf * (20, 40)])
    anno = root / "SolarArrayPolygons.geojson"
    anno.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": mapping(geo_poly),
            "properties": {"image_name": "sample.tif"},
        }],
    }))

    from solar_panels.loaders import read_bradbury_local
    found = list(read_bradbury_local(root / "images", anno, limit=1))
    assert len(found) == 1
    _, name, arr, polygons, prov, crs, transform = found[0]
    assert len(polygons) == 1
    assert np.allclose(polygons[0].bounds, (20, 20, 40, 40), atol=1)


# Download module: RemoteZip CRC validation
def test_remote_zip_crc_validation():
    """RemoteZip must raise ValueError on CRC mismatch."""
    import io
    import zipfile
    from solar_panels.download import RemoteZip

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("sample.bmp", b"example image bytes" * 100)
    blob = stream.getvalue()

    class FakeDownload:
        def get(self, url, name=None, span=None, limit=None):
            if span:
                return blob[span[0]:span[1] + 1]
            return blob

    archive = RemoteZip(FakeDownload(), [{"key": "PV01.zip", "size": len(blob), "links": {"self": "memory"}}])
    # Valid read should work.
    data = archive.member("sample.bmp")
    assert data == b"example image bytes" * 100
    # Corrupt CRC must raise.
    archive.entries["sample.bmp"]["crc"] = 0
    with pytest.raises(ValueError, match="CRC"):
        archive.member("sample.bmp")


# Pipeline smoke test
def test_full_pipeline_smoke(tmp_path):
    """End-to-end: synthetic Jiang pair → chips → all label formats present."""
    from solar_panels.loaders import read_jiang_local
    from solar_panels.core import chip_image

    root = tmp_path / "PV01"
    root.mkdir()
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[60:120, 60:180] = 1
    Image.fromarray(rgb).save(root / "PV01_000_000.bmp")
    Image.fromarray(mask).save(root / "PV01_000_000_label.bmp")

    out = tmp_path / "outputs" / "pv01"
    for _, name, arr, polygons, prov, crs, transform in read_jiang_local(root, 1, "PV01"):
        result = chip_image(arr, polygons, out, "smoke_000", max_chips=1)
        assert result["chips"] == 1
        assert result["objects"] >= 1

    assert len(list(out.glob("images/*.png"))) == 1
    assert len(list(out.glob("labels/*.txt"))) == 1
    assert len(list(out.glob("labels_seg/*.txt"))) == 1
    assert len(list(out.glob("masks/*.png"))) == 1
    assert len(list(out.glob("overlays/*.png"))) == 1
    assert len(list(out.glob("polygons/*.geojson"))) == 1
    assert len(list(out.glob("metadata/*.json"))) == 1
