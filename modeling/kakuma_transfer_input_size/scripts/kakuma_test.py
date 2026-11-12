"""Test a Freetown-trained detector on every KakumaAerial chip, against several versions of the labels.

    python scripts/kakuma_test.py --weights <best.pt> --out outputs/kakuma_test

Kakuma (Kenya, OAM imagery, about 0.05 m per pixel) labels each panel separately, while the Freetown training labels
are boxes around groups of panels. The labels are therefore also scored with nearby panels merged into one box
(mask dilated by D metres, connected components, box of the original pixels in each group).
Several input sizes are run: 320 is the training size, and 224 makes a model pixel cover about what it covered
in Freetown training (0.05 m chips resized by 0.875 instead of 1.25).
Needs torch + ultralytics (conda env `torch`).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solar_panels.detection_eval import M  # noqa: E402  (team metrics: AP, P/R/F1, false alarms per km2)

MERGE_M = (0.0, 0.5, 1.0, 2.0)  # dilation radius in metres; 0 = labels as they are
GSD_M = 0.05  # Kakuma chips are 0.048 to 0.061 m; the median is used for physical sizes


def gt_boxes(mask: np.ndarray, merge_m: float, gsd: float) -> list[tuple[float, float, float, float]]:
    solar = (mask == 3).astype(np.uint8)
    if not solar.any():
        return []
    radius = int(round(merge_m / gsd))
    grouped = cv2.dilate(solar, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))) if radius else solar
    n, labels = cv2.connectedComponents(grouped, connectivity=8)
    boxes = []
    for k in range(1, n):
        ys, xs = np.where((labels == k) & (solar > 0))
        if xs.size and (xs.max() - xs.min() + 1) >= 2 and (ys.max() - ys.min() + 1) >= 2:
            boxes.append((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)))
    return boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--kakuma", type=Path, default=ROOT / "data" / "raw" / "kakuma")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "kakuma_test")
    ap.add_argument("--conf", type=float, default=0.5, help="confidence for P/R/F1 (the value chosen on Freetown validation)")
    ap.add_argument("--sizes", type=int, nargs="*", default=[224, 320, 416, 512],
                    help="network input sizes to run; 320 is the training size, 224 matches the Freetown ground resolution")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(a.weights)
    files = sorted((a.kakuma / "images").glob("*.tif"))
    rgbs, masks, gsds = [], [], []
    for f in files:
        with rasterio.open(f) as src:
            rgbs.append(np.moveaxis(src.read([1, 2, 3]), 0, -1))
            gsds.append(float(src.res[0]))
        masks.append(np.asarray(Image.open(a.kakuma / "masks" / f.name)))
    gsd = float(np.median(gsds))
    print(f"{len(files)} chips, median GSD {gsd:.4f} m, chips with solar: {sum((m == 3).any() for m in masks)}")

    preds_by_scale = {}
    for imgsz in a.sizes:
        scale_name = f"imgsz_{imgsz}"
        preds = {}
        for i in range(0, len(files), 32):
            batch = [np.ascontiguousarray(r[:, :, ::-1]) for r in rgbs[i:i + 32]]
            for f, r in zip(files[i:i + 32], model.predict(batch, imgsz=imgsz, conf=0.01, iou=0.45, verbose=False)):
                preds[f.stem] = [(tuple(b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        preds_by_scale[scale_name] = preds
        print("predicted", scale_name)

    tile_ground_m = 256 * gsd
    results = {"chips": len(files), "gsd_m": gsd, "conf": a.conf, "runs": {}}
    for scale_name, preds in preds_by_scale.items():
        for merge in MERGE_M:
            gts = {f.stem: gt_boxes(m, merge, gsd) for f, m in zip(files, masks)}
            ev = M.evaluate(preds, gts, a.conf, tile_ground_m, 0.5)
            ev30 = M.evaluate(preds, gts, a.conf, tile_ground_m, 0.3)
            at = ev["at_conf"]
            sizes = [(b[2] - b[0]) * (b[3] - b[1]) * gsd ** 2 for g in gts.values() for b in g]
            results["runs"][f"{scale_name}|merge_{merge:g}m"] = dict(
                scale=scale_name, merge_m=merge, n_gt=ev["n_gt"], median_box_m2=round(float(np.median(sizes)), 2),
                ap50=round(ev["ap50"], 3), ap30=round(ev30["ap50"], 3), precision=round(at["precision"], 3),
                recall=round(at["recall"], 3), f1=round(at["f1"], 3), fp_per_km2=round(ev["negatives"]["fp_per_km2"] or 0, 0),
            )
    (a.out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"{'scale':<20}{'merge':>6}{'n_gt':>6}{'med m2':>8}{'AP50':>7}{'AP30':>7}{'P':>6}{'R':>6}{'F1':>6}{'FP/km2':>8}")
    for r in results["runs"].values():
        print(f"{r['scale']:<20}{r['merge_m']:>5.1f}m{r['n_gt']:>6}{r['median_box_m2']:>8}{r['ap50']:>7}{r['ap30']:>7}{r['precision']:>6}{r['recall']:>6}{r['f1']:>6}{r['fp_per_km2']:>8.0f}")


if __name__ == "__main__":
    main()
