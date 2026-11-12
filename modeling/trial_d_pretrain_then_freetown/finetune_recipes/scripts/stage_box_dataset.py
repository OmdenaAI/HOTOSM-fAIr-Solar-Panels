"""Bring the axis-aligned Freetown dataset into this folder so the trial is self-contained.

    python scripts/stage_box_dataset.py --from <path to the Freetown YOLO dataset>

Images are hard-linked (no extra disk space; copied when linking is not possible), labels and the manifest are copied.
The result, `data/yolo_freetown`, is the same set of tiles as the box models were trained and scored on (the dataset conversion).
"""

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "yolo_freetown")
    a = ap.parse_args()
    n = 0
    for sub in ("images", "labels"):
        for f in (a.src / sub).glob("*/*"):
            dst = a.out / sub / f.parent.name / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                continue
            if sub == "images":
                try:
                    os.link(f, dst)
                except OSError:
                    shutil.copy(f, dst)
            else:
                shutil.copy(f, dst)
            n += 1
    for name in ("manifest.json", "dataset.yaml"):
        shutil.copy(a.src / name, a.out / name)
    # the yaml carries an absolute path: point it at the staged copy
    (a.out / "dataset.yaml").write_text(
        f"path: {a.out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: solar_panel\n", encoding="utf-8")
    print(f"staged {n} files into {a.out}")


if __name__ == "__main__":
    main()
