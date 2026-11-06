"""Validate generated chips, YOLO labels, masks, and assemble a contact sheet.

Usage:
    python verify_outputs.py [output_dir]

Default output_dir is 'outputs'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image


def verify(run_dir: Path) -> int:
    """Return the number of chips validated. Raises AssertionError on any failure."""
    report_path = run_dir / "report.json"
    if not report_path.exists():
        raise SystemExit(f"report.json not found in {run_dir}")

    report = json.loads(report_path.read_text())
    assert report["chip_size"] == 256, "Chip size must be 256"

    # A run that failed (or stopped early without --allow-partial) must not verify as success.
    status = report.get("status")  # absent in reports written before status was recorded
    if status == "failed":
        raise SystemExit(f"Run status is FAILED in {report_path}: nothing was produced; not verifying.")
    if status == "partial" and not report.get("allow_partial"):
        raise SystemExit(
            f"Run status is PARTIAL in {report_path} and --allow-partial was not used; not verifying."
        )

    total = 0
    for ds, summary in report["datasets"].items():
        ds_dir = run_dir / ds
        if not ds_dir.exists():
            continue

        images = sorted(ds_dir.glob("images/*.png"))
        labels = sorted(ds_dir.glob("labels/*.txt"))
        labels_seg = sorted(ds_dir.glob("labels_seg/*.txt"))
        masks = sorted(ds_dir.glob("masks/*.png"))
        polygons = sorted(ds_dir.glob("polygons/*.geojson"))
        overlays = sorted(ds_dir.glob("overlays/*.png"))
        metadata = sorted(ds_dir.glob("metadata/*.json"))

        print(f"\n {ds}")
        print(f"  images:     {len(images)}")
        print(f"  labels:     {len(labels)} (YOLO detection)")
        print(f"  labels_seg: {len(labels_seg)} (YOLO segmentation)")
        print(f"  masks:      {len(masks)} (semantic)")
        print(f"  polygons:   {len(polygons)} (GeoJSON)")
        print(f"  overlays:   {len(overlays)} (QA)")
        print(f"  metadata:   {len(metadata)}")

        # Verify each chip.
        for img_path in images:
            chip_id = img_path.stem
            with Image.open(img_path) as img:
                assert img.size == (256, 256), f"{img_path} is not 256x256"

            # Check YOLO detection labels.
            label_path = ds_dir / "labels" / f"{chip_id}.txt"
            if label_path.exists():
                for line in label_path.read_text().strip().splitlines():
                    parts = line.split()
                    assert parts[0] == "0", f"Expected class 0 in {label_path}"
                    vals = list(map(float, parts[1:]))
                    assert len(vals) == 4, f"Expected 4 detection values in {label_path}"
                    assert all(0 <= v <= 1 for v in vals), f"Out-of-bounds values in {label_path}"

            # Check YOLO segmentation labels.
            seg_path = ds_dir / "labels_seg" / f"{chip_id}.txt"
            if seg_path.exists():
                for line in seg_path.read_text().strip().splitlines():
                    parts = line.split()
                    assert parts[0] == "0", f"Expected class 0 in {seg_path}"
                    vals = list(map(float, parts[1:]))
                    assert len(vals) >= 6 and len(vals) % 2 == 0, f"Expected 3+ vertex pairs in {seg_path}"
                    assert all(0 <= v <= 1 for v in vals), f"Out-of-bounds seg values in {seg_path}"

            # Check semantic mask values.
            mask_path = ds_dir / "masks" / f"{chip_id}.png"
            if mask_path.exists():
                with Image.open(mask_path) as m:
                    unique = set(m.getdata())
                    valid = {0, 1, 255}
                    assert unique.issubset(valid), f"Unexpected mask values in {mask_path}: {unique}"

            total += 1

    # Contact sheet.
    _contact_sheet(run_dir, report)
    print(f"\nValidated {total} chips across {len(report['datasets'])} datasets")
    return total


def _contact_sheet(run_dir: Path, report: dict, cols: int = 4) -> None:
    from PIL import Image as PilImage, ImageDraw as PilDraw

    overlays: list[tuple[str, Path]] = []
    for ds in report["datasets"]:
        ds_dir = run_dir / ds
        if not ds_dir.exists():
            continue
        for p in sorted(ds_dir.glob("overlays/*.png"))[:cols]:
            overlays.append((ds, p))

    if not overlays:
        return

    rows = (len(overlays) + cols - 1) // cols
    row_h = 280
    sheet = PilImage.new("RGB", (cols * 256, rows * row_h), "white")
    draw = PilDraw.Draw(sheet)

    for i, (ds, p) in enumerate(overlays):
        col, row = i % cols, i // cols
        try:
            with PilImage.open(p) as img:
                sheet.paste(img.resize((256, 256)), (col * 256, row * row_h + 24))
        except Exception:
            pass
        draw.text((col * 256 + 4, row * row_h + 4), f"{ds}/{p.name[:14]}", fill="black")

    out = run_dir / "contact_sheet.png"
    sheet.save(out)
    print(f"Contact sheet: {out}")


if __name__ == "__main__":
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs")
    verify(run_dir)
