"""Bring the Freetown dataset and its 10% / 25% train subsets into this folder so the trials are self-contained.

    python scripts/stage_data.py --from <path to the data folder>
    python scripts/stage_data.py --from <path> --replace   # stage fresh copies over existing ones

Images are hard-linked (copied when linking is not possible), labels are copied. Result:
  data/yolo_freetown       full train / val / test (the same tiles as every earlier trial)
  data/yolo_freetown_f10   10% of the train tiles; validation points at the staged yolo_freetown/images/val
  data/yolo_freetown_f25   25% of the train tiles; same validation
The subsets are the ones of the first-pass combination trial, so results are comparable with it.

Each dataset is built in a temporary folder next to its destination, checked (images and labels pair one to one; the full
dataset also matches the tile and box counts of its `manifest.json`) and only then moved into place. An existing
destination is refused unless `--replace` is given, so stale files are never mixed with a new manifest.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ("yolo_freetown", "yolo_freetown_f10", "yolo_freetown_f25")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def link_or_copy(src: Path, dst: Path, hard: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if hard:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy(src, dst)


def stage_tree(src: Path, dst: Path) -> int:
    n = 0
    for sub in ("images", "labels"):
        for f in sorted((src / sub).glob("*/*")):
            if f.is_file():
                link_or_copy(f, dst / sub / f.parent.name / f.name, hard=(sub == "images"))
                n += 1
    return n


def check(root: Path, manifest: dict | None) -> dict:
    """Images and label files must pair one to one in every split; with a manifest the counts must match it too."""
    summary = {}
    for split_dir in sorted((root / "images").iterdir()):
        split = split_dir.name
        images = {p.stem for p in split_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES}
        labels = list((root / "labels" / split).glob("*.txt"))
        stems = {p.stem for p in labels}
        if images != stems:
            raise SystemExit(f"{root.name}/{split}: images and label files do not pair up ({len(images - stems)} images without label, "
                             f"{len(stems - images)} labels without image)")
        found = dict(images=len(images), positive_tiles=sum(1 for p in labels if p.read_text().strip()),
                     boxes=sum(1 for p in labels for line in p.read_text().splitlines() if line.strip()))
        exp = (manifest or {}).get("splits", {}).get(split)
        if exp:
            want = dict(images=exp.get("positives", 0) + exp.get("negatives", 0), positive_tiles=exp.get("positives"), boxes=exp.get("boxes"))
            bad = {k: dict(found=found[k], manifest=v) for k, v in want.items() if v is not None and found[k] != v}
            if bad:
                raise SystemExit(f"{root.name}/{split}: staged files do not match manifest.json: {bad}")
        summary[split] = found
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=Path, required=True, help="folder holding yolo_freetown, yolo_freetown_f10, yolo_freetown_f25")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--replace", action="store_true", help="remove existing destinations and stage fresh copies")
    a = ap.parse_args()
    for name in DATASETS:
        if not (a.src / name / "images").is_dir():
            raise SystemExit(f"{a.src / name} has no images folder; --from must hold {', '.join(DATASETS)}")
    if not (a.src / "yolo_freetown" / "manifest.json").is_file():
        raise SystemExit(f"{a.src / 'yolo_freetown'} has no manifest.json")
    for name in DATASETS:
        out = a.out / name
        if out.exists() and any(out.iterdir()) and not a.replace:
            raise SystemExit(f"{out} already exists; remove it or pass --replace (a staged copy is never patched in place)")

    val_dir = (a.out / "yolo_freetown" / "images" / "val").as_posix()
    for name in DATASETS:
        out = a.out / name
        staging = out.parent / (out.name + ".staging")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        n = stage_tree(a.src / name, staging)
        manifest = None
        if name == "yolo_freetown":
            shutil.copy(a.src / name / "manifest.json", staging / "manifest.json")
            manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
            yaml = f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: solar_panel\n"
        else:
            yaml = f"path: {out.as_posix()}\ntrain: images/train\nval: {val_dir}\nnames:\n  0: solar_panel\n"
        summary = check(staging, manifest)
        (staging / "dataset.yaml").write_text(yaml, encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        staging.rename(out)
        print(f"{name}: {n} files staged; " + ", ".join(f"{s} {c['images']} tiles / {c['boxes']} boxes" for s, c in summary.items()))


if __name__ == "__main__":
    main()
