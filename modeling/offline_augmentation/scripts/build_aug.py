"""Offline augmentation of the Freetown TRAIN split only: writes extra tiles next to the raw data, never touches val or test.

    python scripts/build_aug.py --arm shrink --out data/aug_B2 --seed 0     # mosaics of shrunk tiles (coarser-zoom look)
    python scripts/build_aug.py --arm rot90  --out data/aug_B1 --seed 0     # quarter-turn copies of the positive tiles
    python scripts/build_aug.py --write-yaml                                # dataset yaml files of every arm that exists

Arms
  shrink (B2): the tile of a real coarser zoom is a mosaic of finer tiles, so a 2x2 mosaic of z21 tiles downsampled by 2 looks like a z20 tile
               and a 3x3 mosaic downsampled by 3 like a z19.6 tile. Each mosaic mixes positive train tiles with random train tiles (positive or
               empty), so panels appear at 0.5x and 0.33x of their native size on real rooftops, not on padding. Boxes are scaled with the
               tiles; a box with a short side under 3 px is dropped, the rule the Freetown conversion used.
  rot90 (B1):  every positive train tile once, turned by 90 or 270 degrees (180 degrees is a combination of the two flips the trainer applies
               anyway). Boxes stay tight, which free rotation would not keep.

Every extra tile is named aug_<arm>_<n>.png and written with its YOLO label file; nothing from val or test is read.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TILE = 256
MIN_SIDE_PX = 3.0
ARMS = {"A0": [], "B1": ["data/aug_B1"], "B2": ["data/aug_B2"]}


def read_tile(images: Path, labels: Path, stem: str) -> tuple[Image.Image, list[tuple[float, float, float, float]]]:
    """The tile and its boxes as (x1, y1, x2, y2) in pixels."""
    image = Image.open(images / f"{stem}.png").convert("RGB")
    boxes = []
    path = labels / f"{stem}.txt"
    for line in path.read_text().splitlines() if path.exists() else []:
        if line.strip():
            _, xc, yc, w, h = map(float, line.split())
            boxes.append(((xc - w / 2) * TILE, (yc - h / 2) * TILE, (xc + w / 2) * TILE, (yc + h / 2) * TILE))
    return image, boxes


def write_tile(out: Path, name: str, image: Image.Image, boxes: list[tuple[float, float, float, float]]) -> int:
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    image.save(out / "images" / f"{name}.png")
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = max(x1, 0.0), max(y1, 0.0), min(x2, float(TILE)), min(y2, float(TILE))
        if x2 - x1 >= MIN_SIDE_PX and y2 - y1 >= MIN_SIDE_PX:
            lines.append(f"0 {(x1 + x2) / 2 / TILE:.6f} {(y1 + y2) / 2 / TILE:.6f} {(x2 - x1) / TILE:.6f} {(y2 - y1) / TILE:.6f}")
    (out / "labels" / f"{name}.txt").write_text("\n".join(lines))
    return len(lines)


def rotate_ccw(image: Image.Image, boxes: list, k: int) -> tuple[Image.Image, list]:
    """k quarter turns counter-clockwise of a square tile; a point (x, y) goes to (y, TILE - x) per turn."""
    array = np.rot90(np.asarray(image), k).copy()
    for _ in range(k):
        boxes = [(y1, TILE - x2, y2, TILE - x1) for x1, y1, x2, y2 in boxes]
    return Image.fromarray(array), boxes


def mosaic(tiles: list, grid: int) -> tuple[Image.Image, list]:
    """`grid` x `grid` tiles, each downsampled to its cell (the cell edges split 256 px as evenly as integers allow)."""
    edges = [round(i * TILE / grid) for i in range(grid + 1)]
    canvas = Image.new("RGB", (TILE, TILE))
    boxes_out = []
    for index, (image, boxes) in enumerate(tiles):
        row, col = divmod(index, grid)
        x0, y0, x1, y1 = edges[col], edges[row], edges[col + 1], edges[row + 1]
        canvas.paste(image.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))
        sx, sy = (x1 - x0) / TILE, (y1 - y0) / TILE
        boxes_out += [(b[0] * sx + x0, b[1] * sy + y0, b[2] * sx + x0, b[3] * sy + y0) for b in boxes]
    return canvas, boxes_out


def build(arm: str, data: Path, out: Path, seed: int, n2: int, n3: int) -> dict:
    images, labels = data / "images" / "train", data / "labels" / "train"
    stems = sorted(p.stem for p in images.glob("*.png"))
    positives = [s for s in stems if (labels / f"{s}.txt").exists() and (labels / f"{s}.txt").read_text().strip()]
    rng = random.Random(seed)
    stats = dict(arm=arm, seed=seed, source_split="train", train_tiles=len(stems), positive_tiles=len(positives), written=0, boxes=0, boxes_dropped_thin=0)

    def raw_boxes(tiles):
        return sum(len(t[1]) for t in tiles)

    if arm == "rot90":
        for i, stem in enumerate(positives):
            image, boxes = rotate_ccw(*read_tile(images, labels, stem), rng.choice((1, 3)))
            stats["boxes"] += write_tile(out, f"aug_B1_{i:05d}", image, boxes)
            stats["written"] += 1
    elif arm == "shrink":
        plan = [(2, n2)] + [(3, n3)]
        for grid, count in plan:
            for i in range(count):
                n_pos = grid  # positives per mosaic: 2 in a 2x2, 3 in a 3x3 (the rest are random train tiles, empty or not)
                chosen = rng.sample(positives, n_pos) + [rng.choice(stems) for _ in range(grid * grid - n_pos)]
                rng.shuffle(chosen)
                tiles = [read_tile(images, labels, s) for s in chosen]
                image, boxes = mosaic(tiles, grid)
                kept = write_tile(out, f"aug_B2_g{grid}_{i:05d}", image, boxes)
                stats["boxes"] += kept
                stats["boxes_dropped_thin"] += len(boxes) - kept
                stats["written"] += 1
    else:
        raise ValueError(arm)
    # short-side histogram of the written boxes, to compare with the raw train boxes
    sides = []
    for f in (out / "labels").glob("*.txt"):
        sides += [min(float(r.split()[3]), float(r.split()[4])) * TILE for r in f.read_text().splitlines() if r.strip()]
    s = np.array(sides)
    stats["short_side_px"] = dict(under16=int((s < 16).sum()), from16to32=int(((s >= 16) & (s < 32)).sum()), over32=int((s >= 32).sum()))
    (out / "manifest.json").write_text(json.dumps(stats, indent=2))
    return stats


def write_yamls(data: Path) -> None:
    """One dataset yaml per arm: the raw train split plus the arm's extra tiles; val and test are always the raw ones."""
    raw = (data / "yolo_freetown").resolve()
    for arm, extras in ARMS.items():
        extra_dirs = [(ROOT / e / "images").resolve().as_posix() for e in extras if (ROOT / e).exists()]
        if arm != "A0" and not extra_dirs:
            continue
        train = [(raw / "images" / "train").as_posix()] + extra_dirs
        text = f"path: {raw.as_posix()}\ntrain:\n" + "".join(f"  - {t}\n" for t in train) + "val: images/val\ntest: images/test\nnames:\n  0: solar_panel\n"
        (data / f"dataset_{arm}.yaml").write_text(text)
        print("wrote", data / f"dataset_{arm}.yaml", f"({len(train)} train folders)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["shrink", "rot90"])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "yolo_freetown")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n2", type=int, default=1500, help="2x2 mosaics (shrink arm)")
    ap.add_argument("--n3", type=int, default=600, help="3x3 mosaics (shrink arm)")
    ap.add_argument("--write-yaml", action="store_true")
    a = ap.parse_args()
    if a.write_yaml:
        write_yamls(ROOT / "data")
        return
    if a.arm is None or a.out is None:
        sys.exit("give --arm and --out, or --write-yaml")
    if a.out.exists():
        sys.exit(f"{a.out} exists; delete it to rebuild")
    print(json.dumps(build(a.arm, a.data, a.out, a.seed, a.n2, a.n3), indent=2))


if __name__ == "__main__":
    main()
