"""Draw the boxes on a few augmented tiles (and the raw tile a rot90 copy came from) to check the labels by eye.

    python scripts/check_aug.py --out reports/aug_check.png
"""
import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TILE = 256


def draw(ax, path: Path, labels: Path, title: str) -> None:
    ax.imshow(Image.open(path).convert("RGB"))
    ax.axis("off")
    ax.set_title(title, fontsize=8)
    for line in labels.read_text().splitlines() if labels.exists() else []:
        if line.strip():
            _, xc, yc, w, h = map(float, line.split())
            ax.add_patch(plt.Rectangle(((xc - w / 2) * TILE, (yc - h / 2) * TILE), w * TILE, h * TILE, fill=False, edgecolor="lime", lw=1.2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "aug_check.png")
    a = ap.parse_args()
    rng = random.Random(1)
    b1, b2 = ROOT / "data" / "aug_B1", ROOT / "data" / "aug_B2"
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    rot = rng.sample(sorted((b1 / "images").glob("*.png")), 2)
    mos2 = rng.sample(sorted((b2 / "images").glob("aug_B2_g2_*.png")), 1)
    mos3 = rng.sample(sorted((b2 / "images").glob("aug_B2_g3_*.png")), 1)
    items = [(p, b1 / "labels" / f"{p.stem}.txt", "B1 rot90 " + p.stem) for p in rot] + [(p, b2 / "labels" / f"{p.stem}.txt", "B2 2x2 " + p.stem) for p in mos2] + [(p, b2 / "labels" / f"{p.stem}.txt", "B2 3x3 " + p.stem) for p in mos3]
    for ax, (p, lab, title) in zip(axes[0], items):
        draw(ax, p, lab, title)
    more = rng.sample(sorted((b2 / "images").glob("*.png")), 4)
    for ax, p in zip(axes[1], more):
        draw(ax, p, b2 / "labels" / f"{p.stem}.txt", "B2 " + p.stem)
    plt.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.out, dpi=80)
    print("saved", a.out)


if __name__ == "__main__":
    main()
