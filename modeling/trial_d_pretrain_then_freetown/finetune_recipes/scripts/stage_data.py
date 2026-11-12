"""Bring the Freetown dataset and its 10% / 25% train subsets into this folder so the trials are self-contained.

    python scripts/stage_data.py --from <path to the data folder>

Images are hard-linked (copied when linking is not possible), labels are copied. Result:
  data/yolo_freetown       full train / val / test (the same tiles as every earlier trial)
  data/yolo_freetown_f10   10% of the train tiles; validation points at the staged yolo_freetown/images/val
  data/yolo_freetown_f25   25% of the train tiles; same validation
The subsets are the ones of the first-pass combination trial, so results are comparable with it.
"""

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def link_or_copy(src: Path, dst: Path, hard: bool) -> bool:
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if hard:
        try:
            os.link(src, dst)
            return True
        except OSError:
            pass
    shutil.copy(src, dst)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=Path, required=True, help="folder holding yolo_freetown, yolo_freetown_f10, yolo_freetown_f25")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    for name in ("yolo_freetown", "yolo_freetown_f10", "yolo_freetown_f25"):
        n = 0
        for sub in ("images", "labels"):
            for f in (a.src / name / sub).glob("*/*"):
                n += link_or_copy(f, a.out / name / sub / f.parent.name / f.name, hard=(sub == "images"))
        out = a.out / name
        if name == "yolo_freetown":
            shutil.copy(a.src / name / "manifest.json", out / "manifest.json")
            yaml = f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: solar_panel\n"
        else:
            yaml = f"path: {out.as_posix()}\ntrain: images/train\nval: {(a.out / 'yolo_freetown' / 'images' / 'val').as_posix()}\nnames:\n  0: solar_panel\n"
        (out / "dataset.yaml").write_text(yaml, encoding="utf-8")
        print(f"{name}: {n} files staged")


if __name__ == "__main__":
    main()
