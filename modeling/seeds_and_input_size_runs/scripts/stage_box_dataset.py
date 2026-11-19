"""Bring the axis-aligned Freetown dataset into this folder so the trial is self-contained.

    python scripts/stage_box_dataset.py --from <path to the Freetown YOLO dataset>
    python scripts/stage_box_dataset.py --from <path> --replace   # stage a fresh copy over an existing one

Images are hard-linked (no extra disk space; copied when linking is not possible), labels and the manifest are copied.
The copy is built in a temporary folder next to the destination, checked against `manifest.json` (tile and box counts per
split) and only then moved into place, so a destination never holds files from one source and the manifest of another.
A destination that already exists is refused unless `--replace` is given, in which case it is removed first.
The result, `data/yolo_freetown`, is the same set of tiles as the box models were trained and scored on (the dataset conversion).
"""

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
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
    """Link images and copy labels of every split from src into dst. Returns the number of files staged."""
    n = 0
    for sub in ("images", "labels"):
        for f in sorted((src / sub).glob("*/*")):
            if f.is_file():
                link_or_copy(f, dst / sub / f.parent.name / f.name, hard=(sub == "images"))
                n += 1
    return n


def check_against_manifest(root: Path, manifest: dict) -> dict:
    """Tile and box counts per split must match the manifest; images and label files must pair one to one."""
    summary = {}
    for split, exp in manifest.get("splits", {}).items():
        images = {p.stem for p in (root / "images" / split).glob("*") if p.suffix.lower() in IMAGE_SUFFIXES}
        labels = list((root / "labels" / split).glob("*.txt"))
        stems = {p.stem for p in labels}
        if images != stems:
            raise SystemExit(f"{split}: images and label files do not pair up ({len(images - stems)} images without label, "
                             f"{len(stems - images)} labels without image)")
        boxes = sum(1 for p in labels for line in p.read_text().splitlines() if line.strip())
        positives = sum(1 for p in labels if p.read_text().strip())
        want = dict(images=exp.get("positives", 0) + exp.get("negatives", 0), positive_tiles=exp.get("positives"), boxes=exp.get("boxes"))
        found = dict(images=len(images), positive_tiles=positives, boxes=boxes)
        bad = {k: dict(found=found[k], manifest=v) for k, v in want.items() if v is not None and found[k] != v}
        if bad:
            raise SystemExit(f"{split}: staged files do not match manifest.json: {bad}")
        summary[split] = found
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "yolo_freetown")
    ap.add_argument("--replace", action="store_true", help="remove an existing destination and stage a fresh copy")
    a = ap.parse_args()
    if not (a.src / "manifest.json").is_file():
        raise SystemExit(f"{a.src} has no manifest.json; point --from at the Freetown YOLO dataset folder")
    if a.out.exists() and any(a.out.iterdir()) and not a.replace:
        raise SystemExit(f"{a.out} already exists; remove it or pass --replace (a staged copy is never patched in place)")

    staging = a.out.parent / (a.out.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    n = stage_tree(a.src, staging)
    shutil.copy(a.src / "manifest.json", staging / "manifest.json")
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    summary = check_against_manifest(staging, manifest)
    # the yaml carries an absolute path: point it at the final location of the staged copy
    (staging / "dataset.yaml").write_text(
        f"path: {a.out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: solar_panel\n", encoding="utf-8")

    if a.out.exists():
        shutil.rmtree(a.out)
    staging.rename(a.out)
    print(f"staged {n} files into {a.out}: " + ", ".join(f"{s} {c['images']} tiles / {c['boxes']} boxes" for s, c in summary.items()))


if __name__ == "__main__":
    main()
