"""Visualize prepared chips and their labels.

Shows a chip alongside its YOLO detection boxes, YOLO segmentation polygon,
and semantic mask for any prepared output folder.

Usage
-----
# Show first chip from a prepared dataset (interactive window):
    python scripts/visualize.py outputs/sample_run/pv01

# Show a specific chip by name:
    python scripts/visualize.py outputs/sample_run/pv01 --chip pv01_000__x0_y0

# Save a figure instead of displaying it:
    python scripts/visualize.py outputs/sample_run/pv01 --save outputs/sample_run/pv01_vis.png

# Show N chips in a grid:
    python scripts/visualize.py outputs/sample_run/pv01 --count 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


# Core visualizer
def _draw_detection_boxes(chip_arr: np.ndarray, det_txt: Path) -> np.ndarray:
    """Draw YOLO detection boxes (red) onto a copy of *chip_arr*."""
    vis = chip_arr.copy()
    img = Image.fromarray(vis)
    draw = ImageDraw.Draw(img)
    h, w = chip_arr.shape[:2]
    for line in det_txt.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, xc, yc, bw, bh = map(float, parts)
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 40, 20), width=2)
    return np.array(img)


def _draw_seg_polygons(chip_arr: np.ndarray, seg_txt: Path) -> np.ndarray:
    """Draw YOLO segmentation polygons (blue) onto a copy of *chip_arr*."""
    vis = chip_arr.copy()
    img = Image.fromarray(vis)
    draw = ImageDraw.Draw(img)
    h, w = chip_arr.shape[:2]
    for line in seg_txt.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        coords_flat = list(map(float, parts[1:]))
        xy = [(coords_flat[i] * w, coords_flat[i + 1] * h) for i in range(0, len(coords_flat), 2)]
        if len(xy) >= 3:
            draw.polygon(xy, outline=(30, 120, 255), width=2)
    return np.array(img)


def _mask_overlay(chip_arr: np.ndarray, mask_path: Path, alpha: float = 0.4) -> np.ndarray:
    """Return chip with semantic mask blended in (green = PV, gray = ignored)."""
    vis = chip_arr.copy().astype(np.float32)
    mask = np.array(Image.open(mask_path))
    pv = mask == 1
    ignored = mask == 255
    green = np.array([0, 200, 80], dtype=np.float32)
    gray = np.array([160, 160, 160], dtype=np.float32)
    vis[pv] = vis[pv] * (1 - alpha) + green * alpha
    vis[ignored] = vis[ignored] * (1 - alpha) + gray * alpha
    return vis.clip(0, 255).astype(np.uint8)


def visualize_chip(ds_dir: Path, chip_id: str, save_path: Path | None = None) -> None:
    """Build a 4-panel figure for one chip and show or save it."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        raise SystemExit(
            "matplotlib is required for visualization.\n"
            "Install it: pip install matplotlib"
        )

    chip_img = Image.open(ds_dir / "images" / f"{chip_id}.png")
    chip_arr = np.array(chip_img)

    det_path = ds_dir / "labels" / f"{chip_id}.txt"
    seg_path = ds_dir / "labels_seg" / f"{chip_id}.txt"
    mask_path = ds_dir / "masks" / f"{chip_id}.png"
    meta_path = ds_dir / "metadata" / f"{chip_id}.json"

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    with_det = _draw_detection_boxes(chip_arr, det_path) if det_path.exists() else chip_arr
    with_seg = _draw_seg_polygons(chip_arr, seg_path) if seg_path.exists() else chip_arr
    with_mask = _mask_overlay(chip_arr, mask_path) if mask_path.exists() else chip_arr

    # Read label counts for titles.
    n_det = len(det_path.read_text().strip().splitlines()) if det_path.exists() else 0
    n_seg = len(seg_path.read_text().strip().splitlines()) if seg_path.exists() else 0

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(
        f"{chip_id}  |  source: {meta.get('source_image', '?')}  |  "
        f"origin: {meta.get('chip_origin_px', '?')}  |  CRS: {meta.get('crs', 'chip-local')}",
        fontsize=9,
    )

    axes[0].imshow(chip_arr)
    axes[0].set_title("RGB chip")
    axes[0].axis("off")

    axes[1].imshow(with_det)
    axes[1].set_title(f"YOLO detection ({n_det} box{'es' if n_det != 1 else ''})")
    axes[1].axis("off")

    axes[2].imshow(with_seg)
    axes[2].set_title(f"YOLO segmentation ({n_seg} polygon{'s' if n_seg != 1 else ''})")
    axes[2].axis("off")

    axes[3].imshow(with_mask)
    pv_patch = mpatches.Patch(color=(0, 200 / 255, 80 / 255), label="solar_panel (1)")
    bg_patch = mpatches.Patch(color="white", label="background (0)")
    ig_patch = mpatches.Patch(color=(160 / 255, 160 / 255, 160 / 255), label="ignored (255)")
    axes[3].legend(handles=[pv_patch, bg_patch, ig_patch], loc="lower right", fontsize=7)
    axes[3].set_title("Semantic mask")
    axes[3].axis("off")

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def visualize_grid(ds_dir: Path, count: int = 4, save_path: Path | None = None) -> None:
    """Visualize *count* chips from *ds_dir* in a grid (one row per chip)."""
    chips = sorted(p.stem for p in (ds_dir / "images").glob("*.png"))[:count]
    if not chips:
        raise SystemExit(f"No chips found in {ds_dir / 'images'}")

    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        raise SystemExit("matplotlib is required: pip install matplotlib")

    cols = 4  # RGB / det / seg / mask
    rows = len(chips)
    fig, axes = plt.subplots(rows, cols, figsize=(18, 5 * rows))
    if rows == 1:
        axes = [axes]

    col_titles = ["RGB chip", "YOLO detection", "YOLO segmentation", "Semantic mask"]
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=10, fontweight="bold")

    for row, chip_id in enumerate(chips):
        chip_arr = np.array(Image.open(ds_dir / "images" / f"{chip_id}.png"))
        det_path = ds_dir / "labels" / f"{chip_id}.txt"
        seg_path = ds_dir / "labels_seg" / f"{chip_id}.txt"
        mask_path = ds_dir / "masks" / f"{chip_id}.png"

        panels = [
            chip_arr,
            _draw_detection_boxes(chip_arr, det_path) if det_path.exists() else chip_arr,
            _draw_seg_polygons(chip_arr, seg_path) if seg_path.exists() else chip_arr,
            _mask_overlay(chip_arr, mask_path) if mask_path.exists() else chip_arr,
        ]
        for col, (ax, panel) in enumerate(zip(axes[row], panels)):
            ax.imshow(panel)
            ax.set_ylabel(chip_id, fontsize=7, rotation=0, labelpad=80) if col == 0 else None
            ax.axis("off")

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


# CLI
def main() -> None:
    p = argparse.ArgumentParser(
        description="Visualize prepared solar panel chips (detection, segmentation, masks)",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "ds_dir",
        type=Path,
        help="Dataset output directory, e.g. outputs/sample_run/pv01",
    )
    p.add_argument(
        "--chip",
        type=str,
        default=None,
        help="Chip stem to display (e.g. pv01_000__x0_y0). Default: first chip found.",
    )
    p.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of chips to show in a grid (default: 1).",
    )
    p.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save figure to this path instead of showing an interactive window.",
    )
    a = p.parse_args()

    if not a.ds_dir.exists():
        raise SystemExit(f"Directory not found: {a.ds_dir}")

    if a.count > 1 or a.chip is None and a.count > 1:
        visualize_grid(a.ds_dir, count=a.count, save_path=a.save)
    else:
        chip_id = a.chip
        if chip_id is None:
            chips = sorted(p.stem for p in (a.ds_dir / "images").glob("*.png"))
            if not chips:
                raise SystemExit(f"No chips found in {a.ds_dir / 'images'}")
            chip_id = chips[0]
        visualize_chip(a.ds_dir, chip_id, save_path=a.save)


if __name__ == "__main__":
    main()
