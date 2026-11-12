"""Nested subsets of the Freetown train split for the sample-efficiency runs (10%, 25%).

    python scripts/make_freetown_subsets.py

The subsets are prefixes of one fixed permutation of the train tiles (`splits.nested_fractions`), so the 10% set is inside the 25% set.
Validation and test stay the original folders (the yaml points at them), so every run is scored on the same frozen test split.
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from solar_modeling.splits import nested_fractions  # noqa: E402
SRC = ROOT / "data" / "yolo_freetown"
if not (SRC / "images" / "train").is_dir():
    raise SystemExit(f"{SRC} not found: stage the converted Freetown dataset there first")


def main() -> None:
    train_ids = sorted(p.stem for p in (SRC / "images" / "train").glob("*.png"))
    for fraction, ids in nested_fractions(train_ids, (0.1, 0.25)).items():
        out = ROOT / "data" / f"yolo_freetown_f{round(fraction * 100)}"
        (out / "images" / "train").mkdir(parents=True, exist_ok=True)
        (out / "labels" / "train").mkdir(parents=True, exist_ok=True)
        positives = 0
        for stem in ids:
            shutil.copy(SRC / "images" / "train" / f"{stem}.png", out / "images" / "train" / f"{stem}.png")
            label = SRC / "labels" / "train" / f"{stem}.txt"
            shutil.copy(label, out / "labels" / "train" / f"{stem}.txt")
            positives += bool(label.read_text().strip())
        (out / "dataset.yaml").write_text(
            f"path: {out.as_posix()}\ntrain: images/train\nval: {(SRC / 'images' / 'val').as_posix()}\nnames:\n  0: solar_panel\n",
            encoding="utf-8",
        )
        print(f"{out.name}: {len(ids)} tiles, {positives} with panels")


if __name__ == "__main__":
    main()
