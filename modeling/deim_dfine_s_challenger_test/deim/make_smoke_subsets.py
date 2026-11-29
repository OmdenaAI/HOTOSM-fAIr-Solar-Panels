"""Smoke-test annotation subsets for deim/configs/smoke.yml: 48 positive + 16 empty training tiles and 32 + 32
validation tiles, as COCO files that point at the images where they are (nothing under data/ is copied or changed).

    python deim/make_smoke_subsets.py
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
DATA = ROOT / "data" / "coco_freetown"
if not (DATA / "manifest.json").exists():
    raise SystemExit(f"{DATA} has no manifest.json; run scripts/convert_yolo_to_coco.py first")
random.seed(0)
for split, npos, nneg in (("train", 48, 16), ("valid", 32, 32)):
    src = DATA / split / "_annotations.coco.json"
    coco = json.loads(src.read_text(encoding="utf-8"))
    with_ann = {a["image_id"] for a in coco["annotations"]}
    pos = [im for im in coco["images"] if im["id"] in with_ann]
    neg = [im for im in coco["images"] if im["id"] not in with_ann]
    images = random.sample(pos, npos) + random.sample(neg, nneg)
    keep = {im["id"] for im in images}
    coco["images"] = images
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
    out = ROOT / "deim" / "smoke" / f"{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco), encoding="utf-8")
    print(split, len(images), "images", len(coco["annotations"]), "boxes ->", out)
