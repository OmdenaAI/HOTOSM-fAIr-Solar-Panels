"""CPU inference latency in ms per 256 px tile, measured, for the checkpoints the README compares.

    python      scripts/cpu_latency.py --model rfdetr --name "RF-DETR-S 512 (client)" --weights weights/rfdetr_s_512_s0_client.pth
    python scripts/cpu_latency.py --model deim   --name "DEIM-D-FINE-S 512"      --weights deim/runs/deim_dfine_s_512/best_stg2.pth

Each call times one model on the first --n test tiles (default 100, after 5 warm-up tiles) with the predict() code
path of scripts/evaluate_rfdetr.py or scripts/evaluate_deim.py on --device cpu, batch 1, fp32, so the number covers
resize to the model input, the forward pass and post-processing, exactly what the protocol scorer times on the GPU.
Results merge into one JSON (--out, default reports/cpu_latency.json) under --name, with the CPU, thread count and
torch version. Two interpreters are needed because rfdetr and the DEIM engine live in different environments (see the README).
Run it only when nothing else is training or scoring on this machine: a busy CPU inflates the number.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rfdetr", "deim"], required=True)
    ap.add_argument("--name", required=True, help="row name in the output JSON")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "deim" / "configs" / "deim_dfine_s_512_freetown.yml", help="DEIM yaml (deim only)")
    ap.add_argument("--rfdetr-size", choices=["small", "nano"], default="small")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "coco_freetown")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None, help="torch threads; default = torch's own choice")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "cpu_latency.json")
    a = ap.parse_args()
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    if not (a.data_dir / "test" / "_annotations.coco.json").exists():
        ap.error(f"{a.data_dir} has no test/_annotations.coco.json; run scripts/convert_yolo_to_coco.py first")
    if a.model == "deim":
        if not a.config.exists():
            ap.error(f"DEIM config not found: {a.config}")
        if not (ROOT / "scripts" / "evaluate_deim.py").exists():
            ap.error("--model deim needs scripts/evaluate_deim.py and the DEIM environment of the DEIM challenger task")
    if a.threads:
        torch.set_num_threads(a.threads)

    from evaluate_rfdetr import read_coco_gts

    ids = sorted(read_coco_gts(a.data_dir / "test" / "_annotations.coco.json"))[: a.warmup + a.n]
    images_dir = a.data_dir / "test"
    floor = 0.001
    if a.model == "rfdetr":
        from evaluate_rfdetr import load_model, predict

        model = load_model(a.weights, "cpu", a.rfdetr_size)
        shape = model.model_config.resolution

        def timed(chunk):
            return predict(model, images_dir, chunk, 0, shape, a.batch, floor, False)[1]
    else:
        from evaluate_deim import DeimDetector, predict

        model = DeimDetector(a.config, a.weights, "cpu")
        shape = model.shape

        def timed(chunk):
            return predict(model, images_dir, chunk, 0, shape, a.batch, floor)[1]

    timed(ids[: a.warmup])
    per_tile = []
    for i in range(a.warmup, len(ids), a.batch):
        chunk = ids[i : i + a.batch]
        t0 = time.perf_counter()
        timed(chunk)
        per_tile.append(1000 * (time.perf_counter() - t0) / len(chunk))
    row = dict(model=a.model, weights=str(a.weights), shape=shape, tiles=len(per_tile) * a.batch, batch=a.batch,
               ms_per_tile_mean=statistics.fmean(per_tile), ms_per_tile_median=statistics.median(per_tile),
               ms_per_tile_p90=sorted(per_tile)[int(0.9 * (len(per_tile) - 1))], threads=torch.get_num_threads(),
               cpu=platform.processor(), torch=torch.__version__, measured=time.strftime("%Y-%m-%d %H:%M"))
    out = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
    out[a.name] = row
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{a.name}: {row['ms_per_tile_mean']:.1f} ms/tile mean, {row['ms_per_tile_median']:.1f} median, "
          f"{row['ms_per_tile_p90']:.1f} p90  ({row['tiles']} tiles, batch {a.batch}, {row['threads']} threads, {shape} px)")


if __name__ == "__main__":
    main()
