"""Build the combined pretraining set for v2 (no Freetown): Kakuma, Jiang PV01 and Queens as one YOLO dataset.

    python scripts/build_pretrain_set.py --out data/yolo_pretrain_A

Each source keeps its own resolution (recorded in manifest.json; training uses scale augmentation). Labels are
boxes around the label components. Kakuma labels single panels, so panels within --kakuma-merge-m metres are merged
into one box (mask dilated, connected components, box of the original pixels), which brings its box size nearer to
Freetown's group boxes. Validation is a spatial hold-out inside each source: whole Kakuma tiles, whole PV01
coordinate blocks, whole Queens source images. Empty chips are added to training at --neg-per-pos per positive chip
for Kakuma only (the other sources are positive by construction).
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image

REPO = Path(__file__).resolve().parents[1]  # holds data/raw/<dataset> and outputs/real_run_bq/queens
MIN_SIDE_PX = 3


def boxes_from_mask(solar: np.ndarray, merge_px: int) -> list[tuple[float, float, float, float]]:
    solar = solar.astype(np.uint8)
    if not solar.any():
        return []
    grouped = cv2.dilate(solar, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merge_px + 1,) * 2)) if merge_px else solar
    n, labels = cv2.connectedComponents(grouped, connectivity=8)
    out = []
    for k in range(1, n):
        ys, xs = np.where((labels == k) & (solar > 0))
        if xs.size and xs.max() - xs.min() + 1 >= MIN_SIDE_PX and ys.max() - ys.min() + 1 >= MIN_SIDE_PX:
            out.append((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)))
    return out


def kakuma_items(root: Path, merge_m: float, neg_per_pos: float, seed: int):
    files = sorted((root / "images").glob("*.tif"))
    pos, neg = [], []
    for f in files:
        mask = np.asarray(Image.open(root / "masks" / f.name))
        with rasterio.open(f) as src:
            rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            gsd = float(src.res[0])
        boxes = boxes_from_mask(mask == 3, int(round(merge_m / gsd)))
        key = re.sub(r"_chip_\d+$", "", f.stem)  # whole tile = one spatial group
        (pos if boxes else neg).append((f"kakuma__{f.stem}", key, rgb, boxes, gsd))
    random.Random(seed).shuffle(neg)
    return pos + neg[: int(neg_per_pos * len(pos))]


def pv01_items(root: Path):
    for f in sorted(p for p in root.glob("*.bmp") if not p.stem.endswith("_label")):
        rgb = np.asarray(Image.open(f).convert("RGB"))
        boxes = boxes_from_mask(np.asarray(Image.open(root / f"{f.stem}_label.bmp")) > 0, 0)
        x, y = (int(v) for v in f.stem.split("_")[1:3])
        if boxes:
            yield f"pv01__{f.stem}", (x // 300, y // 300), rgb, boxes, 0.10


def queens_items(root: Path):
    from shapely.geometry import shape

    for meta in sorted((root / "metadata").glob("*.json")):
        stem = meta.stem
        polys = root / "polygons" / f"{stem}.geojson"
        boxes = []
        for ft in json.loads(polys.read_text(encoding="utf-8"))["features"]:
            x0, y0, x1, y1 = shape(ft["geometry"]).bounds
            if x1 - x0 >= MIN_SIDE_PX and y1 - y0 >= MIN_SIDE_PX:
                boxes.append((x0, y0, x1, y1))
        if boxes:
            rgb = np.asarray(Image.open(next((root / "images").glob(stem + ".*"))).convert("RGB"))
            yield f"queens__{stem}", stem.split("__")[0], rgb, boxes, 0.1524


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/yolo_pretrain_A"))
    ap.add_argument("--kakuma-merge-m", type=float, default=0.5)
    ap.add_argument("--neg-per-pos", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", nargs="*", default=[], choices=["kakuma", "pv01", "queens"])
    a = ap.parse_args()

    raw = REPO / "data" / "raw"
    sources = {
        "kakuma": lambda: kakuma_items(raw / "kakuma", a.kakuma_merge_m, a.neg_per_pos, a.seed),
        "pv01": lambda: pv01_items(raw / "PV01_full"),
        "queens": lambda: queens_items(REPO / "outputs" / "real_run_bq" / "queens"),
    }
    manifest = {"kakuma_merge_m": a.kakuma_merge_m, "neg_per_pos": a.neg_per_pos, "val_fraction": a.val_fraction, "seed": a.seed, "sources": {}}
    for split in ("train", "val"):
        (a.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    for name, make in sources.items():
        if name in a.skip:
            continue
        items = list(make())
        groups = defaultdict(list)
        for it in items:
            groups[it[1]].append(it)
        keys = sorted(groups, key=str)
        random.Random(a.seed).shuffle(keys)
        n_val = max(1, round(a.val_fraction * len(keys))) if len(keys) > 1 else 0
        val_keys = set(keys[:n_val])
        stats = {"train": [0, 0], "val": [0, 0], "gsd_m": float(np.median([it[4] for it in items]))}
        for key in keys:
            split = "val" if key in val_keys else "train"
            for stem, _, rgb, boxes, _ in groups[key]:
                h, w = rgb.shape[:2]
                Image.fromarray(rgb).save(a.out / "images" / split / f"{stem}.png")
                lines = [f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}" for x0, y0, x1, y1 in boxes]
                (a.out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
                stats[split][0] += 1
                stats[split][1] += len(boxes)
        manifest["sources"][name] = {"train_images_boxes": stats["train"], "val_images_boxes": stats["val"], "gsd_m": stats["gsd_m"], "groups": len(keys), "val_groups": n_val}
        print(name, manifest["sources"][name])

    (a.out / "dataset.yaml").write_text(f"path: {a.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n", encoding="utf-8")
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
