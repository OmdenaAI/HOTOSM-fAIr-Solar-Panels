# Solar Panels: RF-DETR online degradation, long schedule and RF-DETR-N latency candidate

Question: does online zoom degradation (a fresh downscale drawn for each training tile every epoch) replace the offline degraded copies that `rfdetr_zoom_degradation_training` builds, does a long schedule with EMA-based early stopping add anything, and does RF-DETR-N at 384 px keep the accuracy of RF-DETR-S at half the cost?

Four runs from the COCO base weights on the native Freetown set, the client's recipe otherwise (lr 1e-4, EMA, H/V flips, multi-scale per batch, batch 4 x accumulation 4 for a 6 GB GPU), with three changes: Albumentations `Downscale` on half the training tiles (`--online-degrade 0.5`), 40 epochs with a cosine schedule and early stopping on the EMA model's validation mAP with patience 10 (`--epochs 40 --patience 10 --ema-early-stop --scheduler cosine`), and the two model sizes (`--model small` at 512 px, `--model nano` at 384 px). Every checkpoint is scored under `EVALUATION_PROTOCOL.md`: confidence chosen on validation at native zoom, the test split scored once at zoom 21 to 18, empty tiles re-weighted.

**The factor mistake, kept as part of the record.** `Downscale` acts on the tile after the resize to the training scale (about 512 px), not on the 256 px source, so a factor of 1/8 gives 64 px, which is zoom 19 of a 256 px tile. The first pair of runs (`rfdetr_s_512_online40`, `rfdetr_n_384_online40`) used one `Downscale` with a continuous range 0.125 to 0.5 and area interpolation, so it never trained at zoom 18; its results match that exactly (zoom 19 recovers, zoom 18 does not). The trainer now draws one of three fixed factors per tile, 0.25 / 0.125 / 0.0625 = zoom 20 / 19 / 18 of a 256 px source, Lanczos down and cubic back like the offline copies and the evaluation protocol; the corrected pair is `rfdetr_s_512_online40_fix` and `rfdetr_n_384_online40_fix`. The `train_config_requested.json` of each run shows which `aug_config` it used.

## What is here
| Path | Content |
|---|---|
| `scripts/train_rfdetr.py` | RF-DETR-S / RF-DETR-N training with the client's recipe plus `--online-degrade P`, `--online-degrade-scales`, `--ema-early-stop` and `--scheduler cosine` |
| `scripts/run_online_degradation.sh` | The four runs of this task in order, each scored right after training |
| `scripts/evaluate_rfdetr.py` | Protocol scoring of a checkpoint (validation threshold, test at four zooms, `--save-preds` for the comparison task) |
| `scripts/validation_by_zoom.py` | Adds the validation-at-every-zoom block (`val`) and the split-count check (`splits`) to an older report, reusing its confidence and inference size |
| `scripts/convert_yolo_to_coco.py` | Rebuilds `data/coco_freetown` from the staged YOLO Freetown split |
| `reports/eval_<run>.json` | One report per run: the split counts checked against the manifest (`splits`), the chosen confidence, the validation block at every zoom (`val`) and the test block (`test`), each zoom with AP50, weighted AP50, P, R, F1, recall by size, false boxes per km2 and ms per tile |
| `reports/eval_client_512.json`, `eval_rfdetr_s_512_s0_local.json`, `eval_rfdetr_s_512_zoomaug.json`, `eval_zoomft_from_client_512.json` | The reference rows: the client checkpoint and the offline-copy runs of `rfdetr_s_checkpoint_review` and `rfdetr_zoom_degradation_training` |
| `runs/<run>/` | `metrics.csv` (per-epoch train and validation metrics, EMA and raw), `train_config_requested.json`, `training_config.json` |
| `tests/` | Plumbing tests: scorer metrics, degradation geometry, the Downscale factors, clear messages without data |
| `EVALUATION_PROTOCOL.md`, `configs/eval.yaml` | Scoring rules and the shared evaluation settings |

## Results on the Freetown test split (960 tiles, 657 boxes, 577 empty)

Threshold chosen on validation; false-positive boxes are counted on the 577 empty tiles; ms per tile is unoptimised PyTorch on the GPU at batch 16, measured during scoring; best / last epoch by validation mAP of the EMA model.

| Run | conf | AP50 z21 | F1 z21 | FP boxes z21 | AP50 z19 | AP50 z18 | F1 z18 | FP boxes z18 | ms/tile | best / last ep | time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Client checkpoint (reference) | 0.6 | 0.905 | 0.829 | 2 | 0.723 | 0.356 | 0.210 | 0 | 19.7 | 12 / 20 | - |
| Client recipe from COCO base, native set (reference) | 0.6 | 0.899 | 0.783 | 3 | 0.788 | 0.395 | 0.120 | 0 | 18.2 | 2 / 7 | 1 h 30 |
| Zoom fine-tune from the client checkpoint, offline copies (reference) | 0.6 | 0.908 | 0.824 | 2 | 0.877 | 0.781 | 0.593 | 7 | 22.8 | 1 / 4 | 1 h |
| Zoom-augmented from scratch, offline copies (reference) | 0.5 | 0.910 | 0.822 | 3 | 0.887 | **0.816** | 0.581 | 16 | 22.4 | 4 / 9 | 3 h 50 |
| RF-DETR-S online, first factors (0.125 to 0.5) | 0.5 | 0.904 | 0.805 | 3 | 0.852 | 0.540 | 0.371 | 0 | 17.9 | 5 / 15 | 3 h 46 |
| RF-DETR-N 384 px online, first factors | 0.5 | 0.907 | 0.817 | 3 | 0.858 | 0.541 | 0.420 | 1 | 10.2 | 5 / 12 | 2 h 10 |
| **RF-DETR-S online, corrected factors** | 0.6 | 0.891 | **0.839** | **1** | 0.863 | 0.663 | 0.573 | 2 | 18.3 | 14 / 24 | 4 h 54 |
| **RF-DETR-N 384 px online, corrected factors** | 0.5 | 0.894 | 0.802 | 3 | 0.864 | 0.714 | 0.603 | 2 | **9.6** | 1 / 11 | 1 h 47 |

AP50 by zoom for the four runs:

| Run | z21 | z20 | z19 | z18 | R under 16 px at z21 |
|---|---|---|---|---|---|
| RF-DETR-S online, first factors | 0.904 | 0.895 | 0.852 | 0.540 | 0.36 |
| RF-DETR-N 384 px online, first factors | 0.907 | 0.903 | 0.858 | 0.541 | 0.49 |
| RF-DETR-S online, corrected | 0.891 | 0.885 | 0.863 | 0.663 | 0.42 |
| RF-DETR-N 384 px online, corrected | 0.894 | 0.897 | 0.864 | 0.714 | 0.31 |

Precision and recall at zoom 18 for the corrected pair: S 0.80 / 0.45, N 0.81 / 0.48 (the offline-copy models: 0.65 / 0.54 for the fine-tune, 0.51 / 0.68 for the from-scratch run).

## Findings
* **Online degradation does not replace the offline copies for ranking.** With zoom 18 in the draw, zoom 18 AP50 moves from 0.54 to 0.66 (S) and 0.71 (N), still 0.10 to 0.15 under the offline-copy models (0.78 to 0.82). The likely reason is exposure: at P 0.5 over three zooms a training tile is seen at zoom 18 on one epoch in six, while the offline sets hold a dedicated degraded copy of every positive tile every epoch. More exposure (P 0.75, or a draw weighted towards zoom 18) is the obvious next knob, but the offline copies already do that job for free at build time.
* **It matches them at the operating point, with the fewest false positives.** Zoom 18 F1 0.57 (S) and 0.60 (N) sit inside the offline fine-tune family (0.59 to 0.67, whose seed spread at zoom 18 is about 0.07 F1), with 2 false-positive boxes on the 577 empty tiles against 5 to 16 for the offline-copy models.
* **The long schedule only did something once degradation slowed training.** Without zoom 18 in the draw the EMA early stopping ended the runs at epochs 15 and 12 with the best epoch at 5 for both: on 2,212 positive tiles the model is done by epoch 5 whatever the schedule, and the cosine tail never arrives. The corrected S run is the one run where it mattered (best epoch 14 of 24). Native AP50 of every run (0.89 to 0.91) is inside the noise floor of the recipe family (0.01 AP50, 0.05 F1).
* **The corrected S run has the highest native F1 of any row (0.839, precision 0.863, one false-positive box) and the lowest native AP50 of the S family (0.891, 0.014 under the client's):** the extra augmentation trades ranking for a tighter operating point, both moves at or inside the noise floor.
* **RF-DETR-N at 384 px matches RF-DETR-S at native zoom and costs half.** AP50 0.907 against 0.904 (first pair) and 0.894 against 0.891 (corrected pair), at 10.2 and 9.6 ms per tile against 17.9 and 18.3 for S on this GPU (both unoptimised PyTorch; the CPU and ONNX ratio still has to be measured). Under the corrected recipe it is also better than S at zoom 18 (AP50 0.714 against 0.663). Its best epoch at 1 is noise (its first-pair twin peaked at epoch 5).

## Selection on validation
Validation (935 tiles, 141 with panels, 794 sampled empty tiles, `neg_scale` 23.2) scored at every zoom like test, at the confidence chosen on native-zoom validation; false-positive boxes are counted on the 794 empty validation tiles. The `val` block of every report holds these numbers next to the `test` block.

| Checkpoint | conf | val AP50 z21 | val F1 z21 | FP boxes z21 | val AP50 z19 | val F1 z19 | FP boxes z19 | val AP50 z18 | val F1 z18 | FP boxes z18 | test AP50 z18 | test F1 z18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Zoom fine-tune, offline copies (reference) | 0.6 | 0.818 | 0.625 | 5 | 0.756 | 0.504 | 7 | 0.601 | 0.292 | 10 | 0.781 | 0.593 |
| Zoom-augmented from scratch, offline copies (reference) | 0.5 | 0.822 | 0.624 | 6 | 0.780 | 0.497 | 11 | 0.663 | 0.258 | 26 | 0.816 | 0.581 |
| RF-DETR-S online, first factors | 0.5 | 0.830 | 0.690 | 3 | 0.764 | 0.602 | 2 | 0.399 | 0.230 | 0 | 0.540 | 0.371 |
| RF-DETR-N 384 px online, first factors | 0.5 | 0.815 | 0.601 | 6 | 0.761 | 0.550 | 5 | 0.391 | 0.249 | 1 | 0.541 | 0.420 |
| RF-DETR-S online, corrected | 0.6 | 0.830 | 0.691 | 3 | 0.772 | 0.591 | 4 | 0.574 | 0.418 | 3 | 0.663 | 0.573 |
| RF-DETR-N 384 px online, corrected | 0.5 | 0.812 | 0.664 | 4 | 0.775 | 0.646 | 3 | 0.559 | 0.249 | 11 | 0.714 | 0.603 |

Validation says the same as test, which is why the statement below rests on it: the first pair never reaches zoom 18 (validation AP50 0.39 to 0.40 against 0.60 to 0.66 for the offline copies); the corrected pair gets there at the operating point but not on ranking (zoom 18 AP50 0.56 to 0.57, still under the offline copies); the corrected S run has the best validation F1 of any RF-DETR checkpoint at native zoom (0.691) and at zoom 18 (0.418) with 3 false-positive boxes; and the corrected N run has the best validation F1 at zoom 19 (0.646) but a noisy zoom 18 column (11 false-positive boxes on 794 empty tiles at its 0.5 threshold, F1 0.249), so its coarse-zoom standing is read from zoom 19 and from the test block with that caveat. Native validation AP50 is 0.81 to 0.83 for every run, inside the noise floor.

## Statement
The online path is kept in `scripts/train_rfdetr.py` as the single-stage recipe with the cleanest empty-tile behaviour, not as the candidate: the models trained on offline degraded copies (`rfdetr_zoom_degradation_training`) rank better at coarse zoom and the hard-negative fine-tune there stays the candidate to ship. `runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth` is a usable latency candidate as it stands (native AP50 0.894, zoom 18 F1 0.603 with two false positives, one threshold of 0.5 at every zoom, 9.6 ms per tile). The checkpoint still worth building for a CPU deployment is RF-DETR-N fine-tuned on the hard-negative copies of `rfdetr_zoom_degradation_training`, the recipe that gave S its best coarse-zoom row, about 40 minutes of GPU time. The all-model table and the decision are in `detector_comparison_and_model_choice`.

## Run
```bash
pip install -r requirements.txt                       # after torch and torchvision for your GPU
python -m pytest tests -q
python scripts/convert_yolo_to_coco.py --src data/yolo_freetown --dst data/coco_freetown    # staged YOLO split from the dataset conversion task
bash scripts/run_online_degradation.sh                # the four runs, trained and scored, about 13 GPU hours in all
```
Or one run at a time, for example the corrected RF-DETR-N:
```bash
python scripts/train_rfdetr.py --data-dir data/coco_freetown --run rfdetr_n_384_online40_fix --model nano --online-degrade 0.5 --epochs 40 --patience 10 --ema-early-stop --scheduler cosine
python scripts/evaluate_rfdetr.py --model nano --weights runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth --data-dir data/coco_freetown --out reports/eval_rfdetr_n_384_online40_fix.json --save-preds reports/preds_rfdetr_n_384_online40_fix.json
```
`--online-degrade P` applies `Downscale` to a fraction P of the training tiles, drawing one factor from `--online-degrade-scales` (default `0.0625,0.125,0.25`, zoom 18 / 19 / 20 of a 256 px source) per tile, a fresh draw every epoch; `--online-degrade-scales 0.125,0.25,0.5` is the closest the trainer gets to the first pair, which used a continuous range. The base weights `weights/rf-detr-small.pth` and `weights/rf-detr-nano.pth` are the COCO checkpoints rfdetr downloads on first use; copy them into `weights/` so every run starts from the same file. The trainer stops with a message when `--data-dir` is not a COCO layout. One job at a time on a 6 GB GPU: scoring beside a training run oversubscribes the card (3.1 to 0.5 iterations per second and a CUDA crash).

Not included: the datasets (rebuilt by the conversion script), the base weights, the four `checkpoint_best_total.pth` files (127 MB for S, 121 MB for N) and the saved predictions `reports/preds_<run>.json` (118 to 129 MB each) that `detector_comparison_and_model_choice` rescores. Checkpoints and predictions are available on request, or rebuilt with the commands above.
