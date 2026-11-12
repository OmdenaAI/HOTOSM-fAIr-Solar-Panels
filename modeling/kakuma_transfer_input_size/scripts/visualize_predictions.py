"""Draw the packaged model's detections with their confidence scores on tiles of every dataset.

    python scripts/visualize_predictions.py --onnx <model.onnx> --out outputs/predictions_viz

Reads the fixed evaluation tiles in outputs/external_eval (gt.json + tiles/). For each dataset it picks tiles that
have labels, spread over the sample, plus one tile without labels, and runs the ONNX model through `solar_hot`
(preprocess, ONNX, decode). Colours: solid red = box with confidence >= --conf that matches a label (IoU 0.5), orange =
box >= --conf with no matching label (false alarm), dashed pink = weaker box (--low <= confidence < --conf),
dashed blue = label the model missed at --conf. The number on each box is its confidence.
Needs onnxruntime and matplotlib; the solar-hot library (the v1 package) on PYTHONPATH.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
from solar_hot import decode_detections, parse_postprocess_params, parse_preprocess_params, preprocess_rgb  # noqa: E402


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detect(session, rgb, conf):
    """Boxes `(x1, y1, x2, y2, score)` in tile pixels at confidence >= conf, any tile size."""
    h, w = rgb.shape[:2]
    pre = parse_preprocess_params({})
    raw = session.run(None, {session.get_inputs()[0].name: preprocess_rgb(rgb, pre)})[0]
    dets = decode_detections(raw, parse_postprocess_params({"confidence_threshold": conf}))
    sx, sy = pre.imgsz / w, pre.imgsz / h
    return [(d["x1"] / sx, d["y1"] / sy, d["x2"] / sx, d["y2"] / sy, d["score"]) for d in dets]


def draw(ax, rgb, gts, dets, conf):
    ax.imshow(rgb)
    ax.axis("off")
    matched = set()
    for d in sorted(dets, key=lambda d: -d[4]):
        best = max(((iou(d[:4], g), j) for j, g in enumerate(gts) if j not in matched), default=(0.0, -1))
        hit = d[4] >= conf and best[0] >= 0.5
        if hit:
            matched.add(best[1])
        style = dict(edgecolor="red" if hit else ("orange" if d[4] >= conf else "magenta"), lw=1.8, ls="-" if d[4] >= conf else "--")
        ax.add_patch(plt.Rectangle((d[0], d[1]), d[2] - d[0], d[3] - d[1], fill=False, **style))
        ax.text(d[0], max(d[1] - 2, 6), f"{d[4]:.2f}", color="white", fontsize=7, va="bottom",
                bbox=dict(facecolor=style["edgecolor"], alpha=0.8, pad=0.8, lw=0))
    for j, g in enumerate(gts):
        if j not in matched:
            ax.add_patch(plt.Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, edgecolor="deepskyblue", lw=1.4, ls="--"))
    return len(matched), len(gts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--eval", type=Path, default=ROOT / "outputs" / "external_eval")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "predictions_viz")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--low", type=float, default=0.2)
    ap.add_argument("--per-dataset", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((a.eval / "gt.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])

    for key in [k for k in gt if k != "oam_freetown"]:  # `oam_freetown` mixes train tiles; the test-only set is used
        tiles = gt[key]["tiles"]
        labelled = sorted(t for t, v in tiles.items() if len(v["boxes"]) >= 2)
        empty = sorted(t for t, v in tiles.items() if not v["boxes"])
        step = max(1, len(labelled) // max(1, a.per_dataset - 1))
        chosen = labelled[::step][: a.per_dataset - 1] + empty[:1]
        cols = 3
        rows = int(np.ceil(len(chosen) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5.2 * rows))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, t in zip(np.atleast_1d(axes).ravel(), chosen):
            rgb = np.asarray(Image.open(a.eval / "tiles" / key / f"{t}.png").convert("RGB"))
            gts = [tuple(b) for b in tiles[t]["boxes"]]
            hits, n = draw(ax, rgb, gts, detect(session, rgb, a.low), a.conf)
            ax.set_title(f"{t[:34]}  found {hits}/{n}", fontsize=8)
        fig.suptitle(f"{gt[key]['label']}  |  solid = confidence >= {a.conf} (red matches a label, orange does not), dashed pink = {a.low}-{a.conf}, dashed blue = missed label", fontsize=10)
        plt.tight_layout()
        plt.savefig(a.out / f"{key}.png", dpi=80)
        plt.close(fig)
        print("saved", a.out / f"{key}.png")


if __name__ == "__main__":
    main()
