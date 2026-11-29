"""Offline zoom-degradation copies for training: teach the model what z20, z19 and z18 imagery looks like.

    python scripts/build_zoom_aug.py --src data/coco_freetown --dst data/coco_freetown_zoomaug

Every positive training tile gets one degraded copy (downsample by 2, 4 or 8 with LANCZOS, resize back to 256 px
with BICUBIC, exactly the evaluator's degradation), with the zoom step assigned round-robin so each octave gets a
third of the copies. Labels are unchanged: the box stays the same size in the tile, only detail is lost. One
negative tile in three gets a copy too, so the model also sees empty tiles at coarse zoom. valid and test are
copied untouched: the threshold is still chosen on native-zoom validation, and test is scored once.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

TILE = 256


def degrade(img, shift: int):
    small = img.resize((TILE >> shift, TILE >> shift), Image.LANCZOS)
    return small.resize((TILE, TILE), Image.BICUBIC)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--neg-every", type=int, default=3, help="degrade one negative tile in N (0 = none)")
    ap.add_argument("--shifts", type=int, nargs="+", default=[1, 2, 3], help="zoom steps to simulate (1=z20, 2=z19, 3=z18)")
    ap.add_argument("--keep-native-neg-every", type=int, default=1,
                    help="keep only one native negative tile in N (1 = all); for a short fine-tune set")
    a = ap.parse_args()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists; remove it first")
    if not (a.src / "manifest.json").exists() or not (a.src / "train" / "_annotations.coco.json").exists():
        raise SystemExit(f"{a.src} has no manifest.json or train/_annotations.coco.json; run scripts/convert_yolo_to_coco.py first")
    for split in ("valid", "test"):
        shutil.copytree(a.src / split, a.dst / split)
    shutil.copy2(a.src / "manifest.json", a.dst / "manifest.json")

    src, dst = a.src / "train", a.dst / "train"
    dst.mkdir(parents=True)
    coco = json.loads((src / "_annotations.coco.json").read_text(encoding="utf-8"))
    anns_by_img: dict[int, list] = {}
    for an in coco["annotations"]:
        anns_by_img.setdefault(an["image_id"], []).append(an)
    anns = list(coco["annotations"])
    next_img, next_ann = max(im["id"] for im in coco["images"]) + 1, max(an["id"] for an in anns) + 1
    counts = {f"z{21 - s}": 0 for s in a.shifts}
    k_pos = k_neg = 0
    images = []
    for im in coco["images"]:
        is_pos = im["id"] in anns_by_img
        if not is_pos:
            k_neg += 1
        if is_pos or k_neg % a.keep_native_neg_every == 0:
            shutil.copy2(src / im["file_name"], dst / im["file_name"])
            images.append(im)
        if is_pos:
            shift = a.shifts[k_pos % len(a.shifts)]
            k_pos += 1
        else:
            if not a.neg_every or k_neg % a.neg_every:
                continue
            shift = a.shifts[(k_neg // a.neg_every) % len(a.shifts)]
        stem = Path(im["file_name"]).stem
        name = f"{stem}_z{21 - shift}.png"
        degrade(Image.open(src / im["file_name"]).convert("RGB"), shift).save(dst / name)
        images.append(dict(im, id=next_img, file_name=name))
        for an in anns_by_img.get(im["id"], []):
            anns.append(dict(an, id=next_ann, image_id=next_img))
            next_ann += 1
        counts[f"z{21 - shift}"] += 1
        next_img += 1
    kept = {im["id"] for im in images}
    anns = [an for an in anns if an["image_id"] in kept]
    coco["images"], coco["annotations"] = images, anns
    coco["info"]["description"] += " + offline zoom-degradation copies"
    (dst / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    print(json.dumps(dict(train_images=len(images), train_boxes=len(anns), degraded_copies=counts), indent=2))


if __name__ == "__main__":
    main()
