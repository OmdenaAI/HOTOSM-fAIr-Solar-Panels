"""Run an exported RF-DETR ONNX model on a folder of tiles with ONNX Runtime on the CPU and write the boxes.

    python scripts/predict_onnx.py --onnx weights/rfdetr-nano.onnx --tiles path/to/tiles --out predictions.json
    python scripts/predict_onnx.py --onnx weights/rfdetr-nano.onnx --tiles path/to/tiles --out predictions.json --conf 0.5 --csv boxes.csv

Pre- and post-processing are rfdetr's own exported-model helpers (the same steps as RFDETR.predict() and as
scripts/evaluate_onnx.py): to_tensor, bilinear resize to the model input, ImageNet normalisation; per-class sigmoid,
top-300 query/class pairs, boxes back to pixels of the input tile. Only class 0 (solar_panel) is kept. The default
confidence (0.5) is the one chosen on validation for the RF-DETR-N 384 candidate and holds at every zoom level the
protocol tests (zoom 21 to 18); pass --conf to override it, or --conf 0.001 to keep every box for your own thresholding.

Output JSON: {"onnx": ..., "conf": ..., "tiles": N, "boxes": {"<tile stem>": [[x1, y1, x2, y2, score], ...]}}, every tile
listed, empty tiles with an empty list; --csv adds one row per box (tile, x1, y1, x2, y2, score). Coordinates are
pixels of the tile as read from disk, origin top left.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--onnx", type=Path, required=True, help="exported model (scripts/export_onnx.py)")
    ap.add_argument("--tiles", type=Path, required=True, help="folder of tile images (png, jpg, tif), searched recursively")
    ap.add_argument("--out", type=Path, required=True, help="JSON with the boxes per tile")
    ap.add_argument("--csv", type=Path, default=None, help="also write one row per box")
    ap.add_argument("--conf", type=float, default=0.5, help="keep boxes with score >= conf (default 0.5, the validation choice)")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime intra-op threads (default: the runtime's choice)")
    ap.add_argument("--num-select", type=int, default=300)
    a = ap.parse_args()
    if not a.onnx.exists():
        ap.error(f"ONNX model not found: {a.onnx} (export one with scripts/export_onnx.py)")
    if not a.tiles.is_dir():
        ap.error(f"tiles folder not found: {a.tiles}")
    files = sorted(p for p in a.tiles.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        ap.error(f"no tile images (png, jpg, tif) under {a.tiles}")

    from PIL import Image
    from rfdetr.export.inference import decode_detections, preprocess_to_nchw

    from evaluate_onnx import make_session

    sess, input_name, (c, h, w), boxes_i, logits_i, ort_version = make_session(a.onnx, a.threads)
    boxes: dict[str, list[list[float]]] = {}
    t0 = time.perf_counter()
    for p in files:
        img = Image.open(p).convert("RGB")
        out = sess.run(None, {input_name: preprocess_to_nchw(img, h, w, c)})
        d = decode_detections(out[boxes_i][0], out[logits_i][0], (img.width, img.height), threshold=a.conf,  # rfdetr takes (width, height)
                              num_select=a.num_select, background_class_id=None)
        keep = d.class_id == 0
        boxes[p.stem] = [[*map(lambda v: round(float(v), 2), b), round(float(s), 4)]
                         for b, s in zip(d.xyxy[keep].tolist(), d.confidence[keep].tolist())]
    ms = 1000 * (time.perf_counter() - t0) / len(files)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(onnx=str(a.onnx), input_shape=[c, h, w], onnxruntime=ort_version, conf=a.conf,
                                     tiles=len(files), boxes=boxes), indent=1), encoding="utf-8")
    if a.csv:
        with a.csv.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["tile", "x1", "y1", "x2", "y2", "score"])
            for t, bs in boxes.items():
                for b in bs:
                    wr.writerow([t, *b])
    n_boxes = sum(len(b) for b in boxes.values())
    n_tiles = sum(1 for b in boxes.values() if b)
    print(f"{len(files)} tiles, {n_boxes} boxes on {n_tiles} tiles at conf {a.conf}, {ms:.0f} ms per tile including the first-call warm-up; written {a.out}")


if __name__ == "__main__":
    main()
