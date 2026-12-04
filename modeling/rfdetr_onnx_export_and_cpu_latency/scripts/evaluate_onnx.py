"""Score an exported RF-DETR ONNX model under the protocol with ONNX Runtime on the CPU, check parity against the
PyTorch predictions, and measure CPU ms per 256 px tile at batch 1.

    python scripts/evaluate_onnx.py --onnx reports/onnx/rfdetr_s_hardneg/inference_model.onnx \
        --preds reports/preds_zoomft_hardneg.json --report reports/eval_zoomft_hardneg.json \
        --data-dir data/coco_freetown --out reports/onnx/eval_onnx_rfdetr_s_hardneg.json

Pre- and post-processing are rfdetr's own exported-model helpers (preprocess_to_nchw: to_tensor, bilinear resize
without antialias, ImageNet normalisation; decode_detections: per-class sigmoid, top-300 query/class pairs, cxcywh
to pixel xyxy), i.e. the same steps as RFDETR.predict(). Only class 0 (solar_panel) is kept, as in evaluate_rfdetr.py.
The confidence is the one the PyTorch report chose on validation; the test split is scored at the same zooms as the
report. Parity per zoom: boxes above the confidence matched at IoU 0.8 between ONNX and PyTorch, score differences
of the matched pairs, and AP50 / F1 side by side. Latency: session.run only, and the whole tile path (read, degrade,
preprocess, run, decode), on N test tiles, batch 1, after a warm-up; nothing else should run on the machine.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_rfdetr import TILE, degrade, load_sets  # noqa: E402
from solar_modeling.metrics import evaluate, iou  # noqa: E402


def make_session(onnx_path: Path, threads: int | None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    names = [o.name for o in sess.get_outputs()]
    boxes_i = next(i for i, n in enumerate(names) if "dets" in n)
    logits_i = next(i for i, n in enumerate(names) if "labels" in n)
    _, c, h, w = inp.shape
    return sess, inp.name, (c, h, w), boxes_i, logits_i, ort.__version__


def predict_tile(sess, input_name, shape, boxes_i, logits_i, img, floor: float, num_select: int):
    from rfdetr.export.inference import decode_detections, preprocess_to_nchw

    c, h, w = shape
    x = preprocess_to_nchw(img, h, w, c)
    t0 = time.perf_counter()
    out = sess.run(None, {input_name: x})
    run_ms = 1000 * (time.perf_counter() - t0)
    d = decode_detections(out[boxes_i][0], out[logits_i][0], (TILE, TILE), threshold=floor, num_select=num_select,
                          background_class_id=None)
    keep = d.class_id == 0
    preds = [(tuple(map(float, b)), float(s)) for b, s in zip(d.xyxy[keep].tolist(), d.confidence[keep].tolist())]
    return preds, run_ms


def parity(onnx_preds: dict, torch_preds: dict, conf: float, iou_thr: float = 0.8) -> dict:
    """Match boxes above the confidence between the two runs, tile by tile, greedily by score."""
    n_onnx = n_torch = matched = 0
    score_diffs: list[float] = []
    for tid, tp in torch_preds.items():
        a = sorted([p for p in onnx_preds.get(tid, []) if p[1] >= conf], key=lambda p: -p[1])
        b = sorted([p for p in tp if p[1] >= conf], key=lambda p: -p[1])
        n_onnx += len(a)
        n_torch += len(b)
        used = set()
        for box, s in a:
            best, best_iou = -1, iou_thr
            for j, (bb, ss) in enumerate(b):
                if j in used:
                    continue
                v = iou(box, bb)
                if v >= best_iou:
                    best, best_iou = j, v
            if best >= 0:
                used.add(best)
                matched += 1
                score_diffs.append(abs(s - b[best][1]))
    return dict(iou_threshold=iou_thr, boxes_onnx=n_onnx, boxes_pytorch=n_torch, matched=matched,
                matched_fraction_of_pytorch=matched / n_torch if n_torch else None,
                matched_fraction_of_onnx=matched / n_onnx if n_onnx else None,
                score_abs_diff_mean=statistics.fmean(score_diffs) if score_diffs else None,
                score_abs_diff_max=max(score_diffs) if score_diffs else None)


def main() -> None:
    import yaml
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True, help="PyTorch predictions of the same checkpoint (evaluate_rfdetr.py --save-preds)")
    ap.add_argument("--report", type=Path, required=True, help="PyTorch report of the same checkpoint (its confidence is reused)")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime intra-op threads (default: the runtime's choice)")
    ap.add_argument("--latency-n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--num-select", type=int, default=300)
    ap.add_argument("--latency-only", action="store_true", help="skip the parity pass; measure latency and write it into --out (merged if the file exists)")
    a = ap.parse_args()
    for p in (a.onnx, a.preds, a.report):
        if not p.exists():
            ap.error(f"not found: {p}")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")

    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest, sets, tile_ground_m = load_sets(a.data_dir)
    report = json.loads(a.report.read_text(encoding="utf-8"))
    torch_preds = json.loads(a.preds.read_text(encoding="utf-8"))["preds"]
    conf, floor = report["conf_chosen_on_val"], ev["pred_conf_floor"]
    sess, input_name, shape, boxes_i, logits_i, ort_version = make_session(a.onnx, a.threads)
    gts, scale = sets["test"]["gts"], sets["test"]["scale"]
    ids = list(gts)
    test_dir = a.data_dir / "test"
    out = dict(onnx=str(a.onnx), input_shape=list(shape), pytorch_report=str(a.report), pytorch_preds=str(a.preds),
               conf=conf, conf_floor=floor, num_select=a.num_select, onnxruntime=ort_version, providers=["CPUExecutionProvider"],
               threads=a.threads or "runtime default", cpu=platform.processor(), splits=sets["splits"], test={}, parity={})

    if a.latency_only and a.out.exists():
        out = json.loads(a.out.read_text(encoding="utf-8"))
        out["threads"] = a.threads or "runtime default"
    for shift in ([] if a.latency_only else ev["zoom_shifts"]):
        z = f"z{21 - shift}"
        preds, run_ms = {}, []
        for t in ids:
            img = degrade(Image.open(test_dir / f"{t}.png").convert("RGB"), shift)
            preds[t], ms = predict_tile(sess, input_name, shape, boxes_i, logits_i, img, floor, a.num_select)
            run_ms.append(ms)
        r = evaluate(preds, gts, conf, tile_ground_m, ev["iou"], scale)
        r["ms_per_tile_run"] = statistics.fmean(run_ms)
        out["test"][z] = r
        t = report["test"][z]
        out["parity"][z] = dict(parity(preds, torch_preds[f"test_{z}"], conf),
                                ap50_onnx=r["ap50"], ap50_pytorch=t["ap50"], f1_onnx=r["at_conf"]["f1"], f1_pytorch=t["at_conf"]["f1"],
                                fp_boxes_onnx=r["negatives"]["fp"], fp_boxes_pytorch=t["negatives"]["fp"])
        p = out["parity"][z]
        print(f"{z}: ONNX AP50 {r['ap50']:.3f} F1 {r['at_conf']['f1']:.3f} FP {r['negatives']['fp']} | PyTorch AP50 {t['ap50']:.3f} "
              f"F1 {t['at_conf']['f1']:.3f} FP {t['negatives']['fp']} | matched {p['matched']}/{p['boxes_pytorch']} at IoU 0.8, "
              f"score diff mean {p['score_abs_diff_mean'] or 0:.4f} max {p['score_abs_diff_max'] or 0:.4f} | run {r['ms_per_tile_run']:.1f} ms")

    # latency, batch 1, native zoom: session.run only and the whole tile path
    lat_ids = ids[: a.latency_n]
    for t in lat_ids[: a.warmup]:
        predict_tile(sess, input_name, shape, boxes_i, logits_i, Image.open(test_dir / f"{t}.png").convert("RGB"), floor, a.num_select)
    run_times, total_times = [], []
    for t in lat_ids:
        t0 = time.perf_counter()
        _, ms = predict_tile(sess, input_name, shape, boxes_i, logits_i, Image.open(test_dir / f"{t}.png").convert("RGB"), floor, a.num_select)
        total_times.append(1000 * (time.perf_counter() - t0))
        run_times.append(ms)
    def stats(v):
        v = sorted(v)
        return dict(mean=statistics.fmean(v), median=statistics.median(v), p90=v[int(0.9 * (len(v) - 1))])
    out["latency"] = dict(tiles=len(lat_ids), batch=1, run_ms=stats(run_times), tile_ms=stats(total_times),
                          measured=time.strftime("%Y-%m-%d %H:%M"), cpu_count=os.cpu_count())
    print(f"latency ({len(lat_ids)} tiles, batch 1): session.run median {out['latency']['run_ms']['median']:.1f} ms, "
          f"whole tile median {out['latency']['tile_ms']['median']:.1f} ms, p90 {out['latency']['tile_ms']['p90']:.1f} ms")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("written", a.out)


if __name__ == "__main__":
    main()
