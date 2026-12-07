"""Convert the staged YOLO Freetown dataset to the Roboflow COCO layout that rfdetr trains on.

    python scripts/convert_yolo_to_coco.py --src data/yolo_freetown --dst data/coco_freetown

Output: dst/{train,valid,test}/<tile>.png + _annotations.coco.json, one category "solar_panel" (id 0).
Empty tiles are kept as images with no annotations, in every split, so the negative sample and the
manifest `neg_scale` stay the same as for every other trial. The manifest is copied next to the splits.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

SPLITS = {"train": "train", "val": "valid", "test": "test"}


def convert_split(src: Path, dst: Path, split: str, copy: bool) -> dict:
    img_dir, lbl_dir = src / "images" / split, src / "labels" / split
    out = dst / SPLITS[split]
    out.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    n_pos = 0
    for i, png in enumerate(sorted(img_dir.glob("*.png"))):
        w, h = Image.open(png).size
        images.append(dict(id=i, file_name=png.name, width=w, height=h))
        if copy:
            shutil.copy2(png, out / png.name)
        lbl = lbl_dir / f"{png.stem}.txt"
        boxes = []
        if lbl.exists():
            for line in lbl.read_text().split("\n"):
                if line.strip():
                    _, xc, yc, bw, bh = map(float, line.split())
                    boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h])
        n_pos += bool(boxes)
        for b in boxes:
            anns.append(dict(id=len(anns), image_id=i, category_id=0, bbox=[round(v, 3) for v in b],
                             area=round(b[2] * b[3], 3), iscrowd=0, segmentation=[]))
    coco = dict(
        info=dict(description=f"solar panel tiles, {split} split, converted from the staged YOLO dataset"),
        licenses=[], categories=[dict(id=0, name="solar_panel", supercategory="none")],
        images=images, annotations=anns,
    )
    (out / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return dict(images=len(images), positive_tiles=n_pos, boxes=len(anns))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--no-copy", action="store_true", help="write only the annotation files (images already in place)")
    ap.add_argument("--replace", action="store_true", help="remove an existing --dst first (otherwise a non-empty --dst is refused, "
                                                           "so stale tiles never sit under a fresh manifest)")
    a = ap.parse_args()
    if not (a.src / "manifest.json").exists():
        raise SystemExit(f"{a.src} has no manifest.json; stage the YOLO dataset first (stage_box_dataset.py of the dataset conversion task)")
    if a.dst.exists() and any(a.dst.iterdir()) and not a.no_copy:
        if not a.replace:
            raise SystemExit(f"{a.dst} exists and is not empty; pass --replace to rebuild it")
        shutil.rmtree(a.dst)
    summary = {s: convert_split(a.src, a.dst, s, not a.no_copy) for s in SPLITS}
    manifest = json.loads((a.src / "manifest.json").read_text(encoding="utf-8"))
    for s, info in summary.items():
        m = manifest["splits"][s]
        if info["boxes"] != m["boxes"] or info["images"] != m["positives"] + m["negatives"] or info["positive_tiles"] != m["positives"]:
            shutil.rmtree(a.dst, ignore_errors=True)
            raise SystemExit(f"split {s}: converted {info['images']} images ({info['positive_tiles']} with boxes) / {info['boxes']} boxes "
                             f"but manifest.json says {m['positives'] + m['negatives']} ({m['positives']}) / {m['boxes']}; "
                             "the source is inconsistent, nothing was kept")
    shutil.copy2(a.src / "manifest.json", a.dst / "manifest.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
