"""Run external solar-panel YOLO weights on a fixed sample of every local dataset.

Needs torch + ultralytics (run it in the conda env `torch`). Writes, under --out:
  tiles/<dataset>/*.png   the images that were scored
  gt.json                 per dataset: GSD and, per tile, ground-truth boxes and polygons (tile pixels)
  preds_<model>.json      per dataset and tile: [x0, y0, x1, y1, score] in tile pixels (conf >= 0.01)

Oriented-box models are reduced to the axis-aligned envelope of each rotated box.
Models run natively (ultralytics letterbox to `imgsz`), or with `gsd` set the tile is first resized to that
ground resolution and pasted on a grey canvas, so panel size in pixels matches what the model was trained on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar_panels.dataset_readers import DATASETS, READERS  # noqa: E402

MODELS = {
    "eadx_native": dict(weights="weights/eadx_ign/yolo26l_solar_panel-s4.pt", imgsz=640, gsd=None),
    "eadx_gsd020": dict(weights="weights/eadx_ign/yolo26l_solar_panel-s4.pt", imgsz=640, gsd=0.20),
    # Fine-tuned on OAM Freetown (initialisation ablation, seed 0), trained and scored at 320 px
    "ft_eadx_yolo26l": dict(weights="weights/finetuned/abl_eadx_yolo26l_s0_best.pt", imgsz=320, gsd=None),
    "ft_coco_yolo26l": dict(weights="weights/finetuned/abl_coco_yolo26l_s0_best.pt", imgsz=320, gsd=None),
    "ft_coco_yolo11s": dict(weights="weights/finetuned/abl_coco_yolo11s_s0_best.pt", imgsz=320, gsd=None),
    "zenodo_obb": dict(weights="weights/zenodo_obb/YOLO11nOBB_PanelDetection_best.pt", imgsz=1024, gsd=None),
}


def build_eval_sets(out: Path, limit: int) -> dict:
    gt_path = out / "gt.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
    for key, cfg in DATASETS.items():
        if key in gt:                      # already built: keep the exact tiles earlier results were scored on
            continue
        root = Path(cfg["root"])
        if not root.exists():
            print(f"skip {key}: {root} not found")
            continue
        tdir = out / "tiles" / key
        tdir.mkdir(parents=True, exist_ok=True)
        tiles, gsds = {}, []
        for stem, rgb, geoms, gsd, (w, h) in READERS[cfg["kind"]](cfg, limit):
            if rgb is None:
                continue
            tid = stem.replace("/", "__")
            Image.fromarray(rgb).save(tdir / f"{tid}.png")
            if gsd:
                gsds.append(gsd)
            polys = [g.simplify(0.5).exterior.coords[:] for g in geoms if g.geom_type == "Polygon" and not g.is_empty]
            tiles[tid] = dict(w=int(rgb.shape[1]), h=int(rgb.shape[0]),
                              boxes=[list(g.bounds) for g in geoms], polys=[[list(c) for c in p] for p in polys])
        gt[key] = dict(label=cfg["label"], gsd_m=float(np.median(gsds)) if gsds else cfg["gsd_published"],
                       gsd_src="measured" if gsds else "published", tiles=tiles)
        print(f"{key}: {len(tiles)} tiles, {sum(len(t['boxes']) for t in tiles.values())} objects")
    gt_path.write_text(json.dumps(gt), encoding="utf-8")
    return gt


def predict_tiles(model, spec, rgb_list, gsd_list, device):
    """Return one array of [x0, y0, x1, y1, score] per tile, in the tile's own pixel coordinates."""
    batch, scales = [], []
    sizes = []
    for rgb, gsd in zip(rgb_list, gsd_list):
        s = 1.0
        if spec["gsd"]:
            s = gsd / spec["gsd"]
            nw, nh = max(int(round(rgb.shape[1] * s)), 8), max(int(round(rgb.shape[0] * s)), 8)
            small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            side = max(spec["imgsz"], int(np.ceil(max(nw, nh) / 32) * 32))
            canvas = np.full((side, side, 3), 114, np.uint8)
            canvas[:nh, :nw] = small
            rgb = canvas
        batch.append(np.ascontiguousarray(rgb[:, :, ::-1]))      # ultralytics expects BGR arrays
        scales.append(s)
        sizes.append(batch[-1].shape[0])
    imgsz = max(sizes) if spec["gsd"] else spec["imgsz"]
    out = []
    for r, s in zip(model.predict(batch, imgsz=imgsz, conf=0.01, device=device, verbose=False), scales):
        if r.obb is not None and len(r.obb):
            pts = r.obb.xyxyxyxy.cpu().numpy()                    # (N, 4, 2)
            xyxy = np.concatenate([pts.min(1), pts.max(1)], axis=1)
            conf = r.obb.conf.cpu().numpy()
        elif r.boxes is not None and len(r.boxes):
            xyxy, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        else:
            out.append(np.zeros((0, 5), np.float32))
            continue
        out.append(np.concatenate([xyxy / s, conf[:, None]], axis=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/external_eval"))
    ap.add_argument("--limit", type=int, default=100, help="positive tiles per dataset")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gt = build_eval_sets(a.out, a.limit)

    from ultralytics import YOLO

    for name in a.models:
        dest = a.out / f"preds_{name}.json"
        done = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() and not a.force else {}
        todo = [k for k in gt if k not in done]          # only datasets not scored yet; earlier results stay as they were
        if not todo:
            print(f"{name}: already done ({dest})")
            continue
        spec = MODELS[name]
        model = YOLO(spec["weights"])
        print(f"{name}: task={model.task} classes={model.names} imgsz={spec['imgsz']} gsd={spec['gsd']}")
        preds, t0 = dict(done), time.time()
        for key in todo:
            d = gt[key]
            ids = sorted(d["tiles"])
            preds[key] = {}
            for i in range(0, len(ids), a.batch):
                chunk = ids[i:i + a.batch]
                rgbs = [np.asarray(Image.open(a.out / "tiles" / key / f"{t}.png").convert("RGB")) for t in chunk]
                for t, p in zip(chunk, predict_tiles(model, spec, rgbs, [d["gsd_m"]] * len(chunk), a.device)):
                    preds[key][t] = np.round(p, 2).tolist()
            print(f"  {key}: {len(ids)} tiles, {sum(len(v) for v in preds[key].values())} raw detections ({time.time() - t0:.0f}s)")
        dest.write_text(json.dumps(preds), encoding="utf-8")


if __name__ == "__main__":
    main()
