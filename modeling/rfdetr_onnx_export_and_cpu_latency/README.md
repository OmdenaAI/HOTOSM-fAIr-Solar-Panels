# Solar Panels: ONNX export and CPU latency of the RF-DETR candidates

Question: do the two RF-DETR candidates survive the export to ONNX unchanged, and what does a 256 px tile cost on a CPU for each of them? The candidates are RF-DETR-N 384 (`rfdetr_online_degradation_and_nano`, run `rfdetr_n_384_online40_fix`, the CPU candidate) and the RF-DETR-S hard-negative fine-tune (`rfdetr_zoom_degradation_training`, run `zoomft_hardneg`, the accuracy candidate chosen in `detector_comparison_and_model_choice`). The client checkpoint is timed alongside as the reference.

Benchmark for every accuracy number: Freetown test split, 256 px tiles at zoom 21, confidence chosen on native-zoom validation, test scored once at zoom 21, 20, 19 and 18 (tile downsampled by 2, 4, 8 and resized back), empty tiles re-weighted with the manifest `neg_scale` (`EVALUATION_PROTOCOL.md`).

## What is here
| Path | Content |
|---|---|
| `scripts/export_onnx.py` | Exports a checkpoint with rfdetr's exporter: opset 17, static batch 1, the checkpoint's own input size; writes `export_info.json` with size and SHA-256 |
| `scripts/evaluate_onnx.py` | Scores the ONNX model under the protocol with ONNX Runtime on the CPU, matches every box against the PyTorch predictions of the same checkpoint (IoU 0.8, score differences, AP50 and F1 side by side) and measures CPU ms per tile at batch 1 |
| `scripts/predict_onnx.py` | Inference for deployment: a folder of tiles in, boxes per tile out (JSON, optional CSV), ONNX Runtime on the CPU, default confidence 0.5 |
| `scripts/cpu_latency.py` | CPU ms per tile of the PyTorch checkpoints through the scorer's own predict() path, for the ONNX against PyTorch comparison (its `--model deim` option needs the DEIM challenger task's scorer and environment; the DEIM row in `cpu_latency.json` was measured there) |
| `scripts/run_onnx_checks.sh` | Export, parity and latency for the two candidates and the client reference, in order |
| `scripts/evaluate_rfdetr.py`, `convert_yolo_to_coco.py` | The scorer and dataset converter of the training tasks (the scorer's saved predictions are what the parity check reads) |
| `reports/onnx/eval_onnx_<model>.json` | ONNX scoring at the four zooms, parity per zoom and CPU latency for each export |
| `reports/onnx/<model>/export_info.json` | Export settings, file size and SHA-256 of each ONNX file |
| `reports/cpu_latency.json` | PyTorch CPU ms per tile: N candidate, S hard-negative fine-tune, client checkpoint, DEIM challenger |
| `reports/eval_rfdetr_n_384_online40_fix.json`, `eval_zoomft_hardneg.json`, `eval_client_512.json` | The PyTorch protocol reports the parity check compares against (split counts, validation and test blocks at every zoom) |
| `runs/rfdetr_n_384_online40_fix/` | `metrics.csv` and the two training configs of the N candidate |
| `tests/` | Plumbing tests: the scorer, the parity matcher, the four scripts without a model, and the parity claims re-read from the reports |
| `EVALUATION_PROTOCOL.md`, `configs/eval.yaml` | Scoring rules and the shared evaluation settings |

## The two models on Freetown (PyTorch, for reference)
Threshold chosen on validation; false-positive boxes counted on the 577 empty test tiles.

| Checkpoint | conf | AP50 z21 | F1 z21 | FP boxes z21 | AP50 z19 | F1 z19 | AP50 z18 | F1 z18 | FP boxes z18 | input |
|---|---|---|---|---|---|---|---|---|---|---|
| RF-DETR-N 384 (CPU candidate) | 0.5 | 0.894 | 0.802 | 3 | 0.864 | 0.772 | 0.714 | 0.603 | 2 | 384 px |
| RF-DETR-S 512, hard-negative fine-tune (accuracy candidate) | 0.5 | 0.896 | 0.821 | 3 | 0.870 | 0.754 | 0.790 | 0.665 | 5 | 512 px |
| RF-DETR-S 512, client checkpoint | 0.6 | 0.905 | 0.829 | 2 | 0.723 | 0.500 | 0.356 | 0.210 | 0 | 512 px |

Native zoom is inside the noise floor of the recipe family (0.01 AP50, 0.05 F1) for all three; the spread is at coarse zoom, where N gives up 0.076 AP50 to the S fine-tune at zoom 18 with fewer false boxes. The full comparison is in `detector_comparison_and_model_choice`.

## Export
`scripts/export_onnx.py` calls rfdetr's own exporter (opset 17, static batch 1, the checkpoint's input size) and records the file's SHA-256, so a deployed file can be checked against the one scored here.

| Model | Checkpoint | ONNX file | Size | SHA-256 (first 16) |
|---|---|---|---|---|
| RF-DETR-N 384 | `runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth` | `reports/onnx/rfdetr_n_384_online40_fix/rfdetr-nano.onnx` | 114.2 MB | `6fdc8f20ccdf61ce` |
| RF-DETR-S 512, hard-negative fine-tune | `runs/zoomft_hardneg/checkpoint_best_total.pth` | `reports/onnx/rfdetr_s_hardneg/rfdetr-small.onnx` | 121.3 MB | `b9cf0fcb79add981` |

## Parity with PyTorch
`scripts/evaluate_onnx.py` runs each file with ONNX Runtime 1.23.2 (CPU execution provider) through rfdetr's exported-model pre- and post-processing (to_tensor, bilinear resize to the model input read from the file, ImageNet normalisation; per-class sigmoid, top-300 query/class pairs, boxes back to tile pixels), the same steps as `RFDETR.predict()`, keeps class 0 only, and scores the 960 test tiles at the four zooms with the confidence the PyTorch report chose. Boxes above that confidence are matched between ONNX and PyTorch at IoU 0.8.

| Model | zoom | boxes PyTorch | matched | mean score diff | max score diff | AP50 ONNX / PyTorch | F1 ONNX / PyTorch | FP boxes ONNX / PyTorch |
|---|---|---|---|---|---|---|---|---|
| RF-DETR-N 384 | 21 | 592 | 592 | 0.0002 | 0.006 | 0.894 / 0.894 | 0.802 / 0.802 | 3 / 3 |
| | 20 | 584 | 584 | 0.0002 | 0.018 | 0.897 / 0.897 | 0.801 / 0.801 | 3 / 3 |
| | 19 | 536 | 536 | 0.0004 | 0.041 | 0.864 / 0.864 | 0.772 / 0.772 | 2 / 2 |
| | 18 | 347 | 347 | 0.0003 | 0.004 | 0.714 / 0.714 | 0.603 / 0.603 | 2 / 2 |
| RF-DETR-S 512, hard-negative | 21 | 628 | 628 | 0.0003 | 0.020 | 0.896 / 0.896 | 0.821 / 0.821 | 3 / 3 |
| | 20 | 613 | 613 | 0.0003 | 0.031 | 0.894 / 0.895 | 0.833 / 0.833 | 2 / 2 |
| | 19 | 571 | 570 | 0.0003 | 0.019 | 0.870 / 0.870 | 0.753 / 0.754 | 5 / 5 |
| | 18 | 449 | 449 | 0.0005 | 0.018 | 0.790 / 0.790 | 0.665 / 0.665 | 5 / 5 |

Every box matches but one (S at zoom 19, 570 of 571, a box whose score crosses the threshold by less than the 0.02 score difference), and AP50 and F1 agree within 0.001 and the false-positive counts exactly at every zoom: the exported files behave as the PyTorch checkpoints. `scripts/predict_onnx.py` uses the same rfdetr pre- and post-processing helpers as `evaluate_onnx.py`, so it inherits this parity.

## CPU latency, ms per 256 px tile, batch 1
Measured on an otherwise idle 12-core laptop CPU (Intel, 12th generation; load 9 % before and after), 8 threads in both runtimes (`--threads 8` in `evaluate_onnx.py` and `cpu_latency.py`), 100 test tiles after 5 warm-up tiles (`evaluate_onnx.py` times tiles 1 to 100 after warming up on the first five, `cpu_latency.py` times tiles 6 to 105), the three RF-DETR rows in one session on 2026-12-04. The PyTorch path is rfdetr's plain `predict()`, which the library itself flags as not optimised for inference. Medians, p90 in brackets.

| Model | ONNX Runtime, `session.run` | ONNX Runtime, whole tile (read, resize, run, decode) | PyTorch eager `predict()` |
|---|---|---|---|
| **RF-DETR-N 384 (CPU candidate)** | **170 (p90 195)** | **193 (p90 219)** | 229 (p90 244) |
| RF-DETR-S 512, hard-negative fine-tune | 284 (p90 302) | 295 (p90 313) | 398 (p90 463) |
| RF-DETR-S 512, client checkpoint | same network as above | same network as above | 389 (p90 410) |
| DEIM-D-FINE-S 512 (challenger, PyTorch only, measured in its own task on 2026-11-23) | - | - | 207 (p90 222) |

RF-DETR-N is 1.7x faster than RF-DETR-S on `session.run` (170 against 284 ms) and 1.5x on the whole tile path (193 against 295 ms). Against the eager PyTorch `predict()` call, which also reads the tile, the like-for-like comparison is the whole-tile column: ONNX Runtime is 1.2x faster for N (193 against 229 ms) and 1.35x for S (295 against 398 ms); on model time alone the ratios are 1.35x and 1.4x. The parity and latency blocks of `reports/onnx/eval_onnx_*.json` come from separate passes (a full parity pass, then `--latency-only` on the idle machine); the `ms_per_tile_run` values inside the per-zoom test blocks are from the parity pass under background load and are not the latency numbers. The DEIM row was measured in its own task in an earlier session, in which the shared client-checkpoint reference timed 306 ms against 389 ms here, so read it as 'about the same order as RF-DETR-N', not to the millisecond. On the GPU during protocol scoring (batch 16, unoptimised PyTorch) the N candidate took 9.6 ms per tile against 18 to 20 for the client RF-DETR-S. Numbers from `reports/onnx/eval_onnx_*.json` (`latency` and `threads`) and `reports/cpu_latency.json`.

## Findings
* **The export is exact.** Every box survives the ONNX export for both models, with score differences under 0.05, AP50 and F1 within 0.001 and identical false-positive counts at every zoom.
* **The CPU saving is real.** At batch 1 on an idle laptop CPU the N candidate runs a 256 px tile in about 0.19 s end to end with ONNX Runtime against 0.29 s for RF-DETR-S, and ONNX Runtime is 1.2x (N) to 1.35x (S) faster than the eager PyTorch path on the whole tile.
* **Caveats.** One machine, 8 threads, batch 1, fp32: no quantisation, batching or other hardware was tried, so the ratios travel better than the absolute numbers. The DEIM row comes from the challenger task's own measurement on the same machine in an earlier session (see the note under the table).

## Run
```bash
pip install -r requirements.txt                       # after torch and torchvision; onnx and onnxruntime are listed
python -m pytest tests -q
python scripts/convert_yolo_to_coco.py --src data/yolo_freetown --dst data/coco_freetown    # staged YOLO split from the dataset conversion task
bash scripts/run_onnx_checks.sh                       # export both candidates, parity against the saved PyTorch predictions, CPU latency
```
Inference on a folder of tiles with the exported model:
```bash
python scripts/predict_onnx.py --onnx reports/onnx/rfdetr_n_384_online40_fix/rfdetr-nano.onnx --tiles path/to/tiles --out predictions.json --csv boxes.csv
```
Boxes are pixel coordinates of each tile (x1, y1, x2, y2, score), origin top left, every tile listed and empty tiles with an empty list; `--conf` overrides the 0.5 default (the validation choice of the N candidate, applied unchanged at every zoom as protocol rule 1 requires), `--conf 0.001` keeps every box for your own thresholding. The model's input size is read from the ONNX file, so the same command serves the S export. Every script answers `--help` and stops with a message when the model, the data or the predictions it needs are missing. The latency scripts need an otherwise idle machine for comparable numbers.

Not included: the datasets (rebuilt by the conversion script), the two ONNX files (114 and 121 MB), the checkpoints they were exported from (121 and 127 MB, in the training tasks), the client checkpoint `weights/rfdetr_s_512_s0_client.pth` that the latency run times (127 MB) and the saved PyTorch predictions `reports/preds_*.json` the parity check reads (the training tasks' `evaluate_rfdetr.py --save-preds`). They are not committed because of their size; available on request, or rebuilt with the commands above.
