"""Gallery of DeepSolar (Roboflow v7 COCO export) samples with segmentation overlays.
Usage: deepsolar_check.py DEEPSOLAR_DIR OUT_PNG"""
import json, random, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

root, out = Path(sys.argv[1]), sys.argv[2]
random.seed(0)
fig, axes = plt.subplots(3, 6, figsize=(18, 9.5))
for row, split in zip(axes, ["train", "valid", "test"]):
    d = json.load(open(root / split / "_annotations.coco.json"))
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    with_pv = [i for i in d["images"] if i["id"] in anns]
    for ax, im in zip(row, random.sample(with_pv, 6)):
        ax.imshow(Image.open(root / split / im["file_name"]).convert("RGB"))
        for a in anns[im["id"]]:
            for seg in a["segmentation"]:
                ax.add_patch(Polygon([(seg[k], seg[k + 1]) for k in range(0, len(seg), 2)],
                                     closed=True, fill=False, edgecolor="yellow", linewidth=1.5))
        ax.set_title(f"{split}: {len(anns[im['id']])} panel(s)", fontsize=8)
        ax.axis("off")
fig.suptitle("DeepSolar (Roboflow v7): 256 px JPEG, no CRS/affine, GSD unknown", fontsize=11)
plt.tight_layout(); plt.savefig(out, dpi=70)
print("saved", out)
