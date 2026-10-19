"""Command-line data-preparation entry point.

Usage examples
# Auto-download Bradbury + Jiang PV01/PV03 (internet required on first run):
    python -m solar_panels prepare --auto --output outputs/sample_run

# Local files only:
    python -m solar_panels prepare \
        --bradbury-images data/raw/bradbury/images \
        --bradbury-geojson data/raw/bradbury/SolarArrayPolygons.geojson \
        --jiang-pv01 data/raw/PV01.zip \
        --jiang-pv03 data/raw/PV03_sample \
        --queens data/raw/queens \
        --bdappv-ign data/raw/bdappv/ign \
        --sample-images 2 \
        --max-chips-per-image 4 \
        --output outputs/sample_run

# Inspect available pairs without processing:
    python -m solar_panels inspect --jiang-pv01 data/raw/PV01.zip
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .core import chip_image
from .loaders import (
    read_bradbury_local,
    read_bdappv_ign_local,
    read_jiang_local,
    read_kakuma_local,
    read_queens_local,
)


def _make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="solar_panels",
        description="Prepare 256 px solar panel detection and segmentation chips.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # inspect
    ins = sub.add_parser("inspect", help="Report available image/annotation pairs")
    ins.add_argument("--jiang-pv01", type=Path)
    ins.add_argument("--jiang-pv03", type=Path)
    ins.add_argument("--bradbury-images", type=Path)
    ins.add_argument("--bradbury-geojson", type=Path)
    ins.add_argument("--queens", type=Path)
    ins.add_argument("--bdappv-ign", type=Path)
    ins.add_argument("--kakuma", type=Path)

    # prepare
    prep = sub.add_parser(
        "prepare",
        help="Build YOLO labels (detection + segmentation), masks, polygons, overlays",
    )

    # Dataset paths — local
    prep.add_argument("--bradbury-images", type=Path,
                      help="Directory with georeferenced Bradbury USGS TIFFs")
    prep.add_argument("--bradbury-geojson", type=Path,
                      help="Bradbury SolarArrayPolygons.geojson (Figshare v4)")
    prep.add_argument("--jiang-pv01", type=Path,
                      help="Path to PV01.zip or extracted PV01 directory")
    prep.add_argument("--jiang-pv03", type=Path,
                      help="Path to extracted PV03 directory (BMP pairs)")
    prep.add_argument("--queens", type=Path,
                      help="Queens NYC data directory (images/ + labels.geojson or masks/)")
    prep.add_argument("--bdappv-ign", type=Path,
                      help="BDAPPV IGN directory (images/ + masks/); Google campaign excluded")
    prep.add_argument("--kakuma", type=Path,
                      help="KakumaAerial directory (conditional B dataset)")

    # Auto-download mode
    prep.add_argument("--auto", action="store_true",
                      help="Auto-download Bradbury + Jiang PV01/PV03 via Figshare/Zenodo APIs")
    prep.add_argument("--cache", type=Path, default=Path("data/raw"),
                      help="Cache directory for auto-downloaded raw files (default: data/raw)")
    prep.add_argument("--download-budget", type=int, default=180_000_000,
                      help="Max bytes to transfer in auto-download mode (default: 180 MB)")

    # Processing options
    prep.add_argument("--output", type=Path, default=Path("outputs"),
                      help="Root output directory")
    prep.add_argument("--sample-images", type=int, default=2,
                      help="Max source images per dataset (default: 2)")
    prep.add_argument("--bradbury-images-count", type=int, default=None,
                      help="Override --sample-images for Bradbury specifically")
    prep.add_argument("--jiang-images-count", type=int, default=None,
                      help="Override --sample-images for Jiang (per subset)")
    prep.add_argument("--max-chips-per-image", type=int, default=4,
                      help="Max chips per source image (default: 4)")
    prep.add_argument("--chip-size", type=int, default=256,
                      help="Chip size in pixels; must be 256 (default: 256)")
    prep.add_argument("--min-object-area", type=float, default=4.0,
                      help="Min intersection area in pixels² (default: 4)")
    prep.add_argument("--keep-empty", action="store_true",
                      help="Emit chips with no foreground (hard negatives)")

    return p


def _inspect(a: argparse.Namespace) -> None:
    """Report available pairs for each supplied dataset."""
    from zipfile import ZipFile
    from .loaders import _jiang_pairs

    for attr, label in [("jiang_pv01", "Jiang PV01"), ("jiang_pv03", "Jiang PV03")]:
        v = getattr(a, attr, None)
        if not v:
            continue
        v = Path(v)
        if v.is_dir():
            files = [str(p) for p in v.rglob("*") if p.is_file()]
        else:
            with ZipFile(v) as z:
                files = z.namelist()
        print(f"{label}: {len(_jiang_pairs(files))} matching image/mask pairs in {v}")

    if getattr(a, "bradbury_geojson", None):
        obj = json.loads(Path(a.bradbury_geojson).read_text())
        features = obj.get("features", [])
        images = {(f.get("properties") or {}).get("image_name") for f in features}
        images.discard(None)
        print(f"Bradbury GeoJSON: {len(features)} polygons across {len(images)} source images")

    for attr, label in [("queens", "Queens NYC"), ("bdappv_ign", "BDAPPV IGN"), ("kakuma", "KakumaAerial")]:
        v = getattr(a, attr, None)
        if not v:
            continue
        v = Path(v)
        imgs = sum(1 for p in v.rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg"})
        print(f"{label}: {imgs} files under {v}")


def _prepare(a: argparse.Namespace) -> None:
    """Run the preparation pipeline."""
    if a.chip_size != 256:
        raise SystemExit("Error: --chip-size must be 256 for this sprint")
    if a.sample_images < 1 or a.max_chips_per_image < 1:
        raise SystemExit("Error: sample and chip limits must be positive")
    if bool(getattr(a, "bradbury_images", None)) != bool(getattr(a, "bradbury_geojson", None)):
        raise SystemExit("Error: Bradbury requires both --bradbury-images and --bradbury-geojson")

    bradbury_count = a.bradbury_images_count if a.bradbury_images_count else a.sample_images
    jiang_count = a.jiang_images_count if a.jiang_images_count else a.sample_images

    a.output.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "chip_size": 256,
        "label_formats": ["yolo_detection", "yolo_segmentation", "semantic_mask"],
        "datasets": {},
        "issues": [],
    }

    # Build job list
    jobs: list[tuple[str, object]] = []  # (dataset_key, generator)

    if a.auto:
        from .download import Download
        from .sources import bradbury as dl_bradbury, jiang as dl_jiang
        dl = Download(a.cache, budget=a.download_budget)

        def _auto_bradbury():
            for src, name, pil_img, annots, prov in dl_bradbury(dl, bradbury_count):
                import numpy as np
                arr = np.array(pil_img)
                from shapely.geometry import Polygon
                polygons = [poly for _, poly in annots]
                full_prov = dict(**prov, source=src)
                yield src, name, arr, polygons, full_prov, None, None

        jobs.append(("bradbury", _auto_bradbury()))
        for subset in ("PV01", "PV03"):
            def _make_jiang_gen(sub=subset):
                for src, name, pil_img, annots, prov in dl_jiang(dl, jiang_count, sub):
                    import numpy as np
                    arr = np.array(pil_img)
                    polygons = list(annots)
                    full_prov = dict(**prov, source=src)
                    yield src, name, arr, polygons, full_prov, None, None
            jobs.append((subset.lower(), _make_jiang_gen()))

    else:
        if getattr(a, "bradbury_images", None) and a.bradbury_geojson:
            jobs.append(("bradbury", read_bradbury_local(a.bradbury_images, a.bradbury_geojson, bradbury_count)))
        if getattr(a, "jiang_pv01", None):
            jobs.append(("pv01", read_jiang_local(a.jiang_pv01, jiang_count, "PV01")))
        if getattr(a, "jiang_pv03", None):
            jobs.append(("pv03", read_jiang_local(a.jiang_pv03, jiang_count, "PV03")))
        if getattr(a, "queens", None):
            jobs.append(("queens", read_queens_local(a.queens, a.sample_images)))
        if getattr(a, "bdappv_ign", None):
            jobs.append(("bdappv_ign", read_bdappv_ign_local(a.bdappv_ign, a.sample_images)))
        if getattr(a, "kakuma", None):
            jobs.append(("kakuma", read_kakuma_local(a.kakuma, a.sample_images)))

    if not jobs:
        raise SystemExit(
            "Error: provide at least one dataset path, or use --auto for Bradbury + Jiang"
        )

    for dataset_key, generator in jobs:
        summary: dict = {
            "images_loaded": 0,
            "chips": 0,
            "objects": 0,
            "label_formats": ["yolo_detection", "yolo_segmentation", "semantic_mask"],
            "issues": [],
        }
        try:
            for idx, (src, name, arr, polygons, prov, crs, transform) in enumerate(generator):
                res = chip_image(
                    arr,
                    polygons,
                    a.output / dataset_key,
                    f"{dataset_key}_{idx:03d}",
                    size=a.chip_size,
                    max_chips=a.max_chips_per_image,
                    min_area=a.min_object_area,
                    keep_empty=a.keep_empty,
                    source=name,
                    crs=crs,
                    transform=transform,
                )
                summary["images_loaded"] += 1
                summary["chips"] += res["chips"]
                summary["objects"] += res["objects"]
                summary["issues"] += [f"{name}: {v}" for v in res["issues"]]
                print(
                    f"  {dataset_key} [{idx}] {name}: "
                    f"{res['chips']} chips, {res['objects']} boxes"
                )
        except Exception as exc:
            summary["issues"].append(f"ERROR: {exc}")

        if summary["images_loaded"] == 0:
            summary["issues"].append(
                "No matching image/label pairs found. Check the dataset layout in the README."
            )
        if dataset_key in ("pv01", "pv03"):
            summary["issues"].append(
                "Jiang BMP names encode a center coordinate but are not a verified per-pixel "
                "affine/CRS; outputs remain chip-local until independent georeferencing is confirmed."
            )

        report["datasets"][dataset_key] = summary
        report["issues"] += [f"{dataset_key}: {v}" for v in summary["issues"]]
        print(
            f"{dataset_key}: {summary['images_loaded']} images, "
            f"{summary['chips']} chips, {summary['objects']} boxes"
        )

    # Write report.json
    report_path = a.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport: {report_path}")

    # Write annotation_issues.md
    note = [
        "# Annotation issues and sample audit",
        "",
        f"Run: {report['timestamp_utc']}",
        "",
        "## Label formats",
        "",
        "| Format | File | Specification |",
        "|---|---|---|",
        "| YOLO detection | `labels/*.txt` | `0 xc yc w h` — box center and size, normalized 0..1 |",
        "| YOLO segmentation | `labels_seg/*.txt` | `0 x1 y1 x2 y2 ...` — polygon vertices, normalized 0..1 |",
        "| Semantic mask | `masks/*.png` | 0=background, 1=solar_panel, 255=ignored |",
        "",
        "## Dataset summary",
        "",
        "| Dataset | Images | Chips | Boxes |",
        "|---|---:|---:|---:|",
    ]
    for ds, s in report["datasets"].items():
        note.append(f"| {ds} | {s['images_loaded']} | {s['chips']} | {s['objects']} |")
    note += [
        "",
        "## Automated findings (requires manual overlay inspection)",
        "",
    ]
    note += [f"- {v}" for v in report["issues"]] or [
        "- None reported by automated checks. Visual QA still required."
    ]
    note += [
        "",
        "## Manual QA checklist",
        "",
        "- [ ] Bradbury: YOLO detection boxes align with solar arrays",
        "- [ ] Bradbury: segmentation polygons follow array outlines",
        "- [ ] Jiang PV01: detection and segmentation boxes align",
        "- [ ] Jiang PV03: detection and segmentation boxes align",
        "- [ ] Queens: boxes and polygons align with rooftop PV",
        "- [ ] BDAPPV IGN: boxes and polygons align (Google campaign excluded)",
        "- [ ] KakumaAerial: boxes align; GSD verified per scene",
        "- [ ] Semantic masks match polygon-filled area",
        "- [ ] No suspicious connected components or fragments",
        "- [ ] Check 2+ overlays per available dataset",
        "",
        "## Known limitations",
        "",
        "- Jiang uses connected nonzero mask regions as instances; adjacent arrays can merge.",
        "- Segmentation polygons are axis-aligned or contour-derived; oriented bounding boxes are not yet implemented.",
        "- Chip-local polygons are preserved but do not substitute for source geographic polygons.",
        "- Bradbury geographic georeferencing depends on source TIFF CRS and image_name matches.",
        "- Semantic masks are rasterized from clipped polygons; thin shapes may be imprecise.",
        "- No train/val/test splits here; splits must avoid geographic leakage (see model plan).",
        "- No source dataset files are redistributed by this repository.",
    ]
    issues_path = a.output / "annotation_issues.md"
    issues_path.write_text("\n".join(note) + "\n", encoding="utf-8")
    print(f"Annotation issues: {issues_path}")

    # Build contact sheet if any chips were created.
    _make_contact_sheet(a.output, report)


def _make_contact_sheet(out: Path, report: dict, cols: int = 4, row_height: int = 280) -> None:
    """Assemble a grid of overlay chips for quick visual QA."""
    from PIL import Image as PilImage, ImageDraw as PilDraw

    overlays = []
    for ds in report["datasets"]:
        ds_overlays = sorted((out / ds / "overlays").glob("*.png"))
        for p in ds_overlays[:cols]:
            overlays.append((ds, p))

    if not overlays:
        return

    rows = (len(overlays) + cols - 1) // cols
    sheet = PilImage.new("RGB", (cols * 256, rows * row_height), "white")
    draw = PilDraw.Draw(sheet)

    for i, (ds, p) in enumerate(overlays):
        col, row = i % cols, i // cols
        try:
            with PilImage.open(p) as img:
                sheet.paste(img.resize((256, 256)), (col * 256, row * row_height + 24))
        except Exception:
            pass
        draw.text((col * 256 + 4, row * row_height + 4), f"{ds}/{p.name[:12]}", fill="black")

    contact_path = out / "contact_sheet.png"
    sheet.save(contact_path)
    print(f"Contact sheet: {contact_path}")


def main(argv=None) -> None:
    p = _make_parser()
    a = p.parse_args(argv)
    if a.command == "inspect":
        _inspect(a)
    elif a.command == "prepare":
        _prepare(a)


if __name__ == "__main__":
    main()
