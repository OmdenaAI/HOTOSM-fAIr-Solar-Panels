#!/usr/bin/env bash
# ONNX export, parity against the PyTorch predictions and CPU latency for the two RF-DETR candidates, one job at a time
# so the timings are not shared. Needs data/coco_freetown (convert_yolo_to_coco.py), the two checkpoints and their
# saved predictions (the training tasks' evaluate_rfdetr.py --save-preds); run it with nothing else on the machine.
set -euo pipefail  # a failed export or check stops the chain; nothing is merged into the latency report after a failure
cd "$(dirname "$0")/.."
python scripts/export_onnx.py --weights runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth --model nano  --out reports/onnx/rfdetr_n_384_online40_fix
python scripts/export_onnx.py --weights runs/zoomft_hardneg/checkpoint_best_total.pth              --model small --out reports/onnx/rfdetr_s_hardneg
python scripts/evaluate_onnx.py --onnx reports/onnx/rfdetr_n_384_online40_fix/rfdetr-nano.onnx --preds reports/preds_rfdetr_n_384_online40_fix.json \
   --report reports/eval_rfdetr_n_384_online40_fix.json --data-dir data/coco_freetown --out reports/onnx/eval_onnx_rfdetr_n_384_online40_fix.json --threads 8
python scripts/evaluate_onnx.py --onnx reports/onnx/rfdetr_s_hardneg/rfdetr-small.onnx --preds reports/preds_zoomft_hardneg.json \
   --report reports/eval_zoomft_hardneg.json --data-dir data/coco_freetown --out reports/onnx/eval_onnx_rfdetr_s_hardneg.json --threads 8
python scripts/cpu_latency.py --model rfdetr --rfdetr-size nano --name "RF-DETR-N 384 (CPU candidate)"         --weights runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth --threads 8
python scripts/cpu_latency.py --model rfdetr                    --name "RF-DETR-S 512 (hard-negative fine-tune)" --weights runs/zoomft_hardneg/checkpoint_best_total.pth --threads 8
python scripts/cpu_latency.py --model rfdetr                    --name "RF-DETR-S 512 (client)"                 --weights weights/rfdetr_s_512_s0_client.pth --threads 8
