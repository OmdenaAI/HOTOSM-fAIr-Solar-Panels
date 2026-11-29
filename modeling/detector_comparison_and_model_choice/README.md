# Solar Panels: Detector comparison, inference-side checks and model choice

Question: with every RF-DETR, DEIM and YOLO11s checkpoint of the solar trials scored under one protocol, which detector goes forward, and do the two cheap inference-side ideas (a zoom-aware threshold, fusing two models) change that answer?

This folder holds no training. It rescores the saved predictions of every checkpoint into one table with three views of the same test tiles, runs the two inference-side checks on those predictions, records the literature pass that ranked the recipe ideas, and writes the decision. The checkpoints themselves come from four sibling folders: `rfdetr_s_checkpoint_review` (the client checkpoint and its checks), `rfdetr_zoom_degradation_training` (fine-tunes and from-scratch runs on degraded copies), `rfdetr_online_degradation_and_nano` (online degradation, long schedule, RF-DETR-N) and `deim_dfine_s_challenger_test` (DEIM-D-FINE-S).

Benchmark for every number: Freetown test split, 256 px tiles at zoom 21, confidence chosen on native-zoom validation, test scored once at zoom 21, 20, 19 and 18 (tile downsampled by 2, 4, 8 and resized back), empty tiles re-weighted with the manifest `neg_scale` (`EVALUATION_PROTOCOL.md`). Noise floor, measured with seed pairs in the training folders: 0.01 AP50 and 0.05 F1 at native zoom, 0.2 on the under-16 px recall band, about 0.07 F1 and 0.015 AP50 at zoom 18. Nothing smaller is reported as a difference.

## What is here
| Path | Content |
|---|---|
| `scripts/summary_all.py` | Rescores every saved prediction set with the protocol threshold into the all-metrics table (box, tile and macro-over-zoom views); writes `reports/summary_all.json` and `.md` |
| `scripts/zoom_threshold.py` | Zoom-aware threshold check: validation degraded like test, threshold per zoom or pooled, applied to the saved test predictions (GPU for the validation passes) |
| `scripts/fuse_preds.py` | Fusion of two models' saved predictions (greedy clustering at IoU 0.55, one box per model per cluster, mean score), scored under the protocol (no GPU) |
| `scripts/evaluate_rfdetr.py`, `scripts/convert_yolo_to_coco.py` | The shared scorer and the YOLO-to-COCO conversion, same files as in the sibling folders |
| `scripts/validation_by_zoom.py` | Adds the validation-at-every-zoom block (`val`) and the split-count check (`splits`) to an older report, reusing its confidence and inference size |
| `solar_modeling/metrics.py` | The scorer's metrics, shared with the YOLO11s trials, plus `average_precision_weighted` |
| `reports/summary_all.md`, `summary_all.json` | The all-metrics table, twelve checkpoints, per zoom in the JSON |
| `reports/zoom_threshold_{client,zoomft,zoomaug,hardneg}.json` | The threshold check for the client checkpoint, the zoom fine-tune, the zoom-augmented from-scratch run and the hard-negative fine-tune |
| `reports/fusion_zoomft_zoomaug.json` | The fusion of the zoom fine-tune and the zoom-augmented from-scratch run |
| `reports/eval_*.json`, `cpu_latency.json` | The per-checkpoint protocol reports (split counts, validation block at every zoom, test block) and the CPU timing, copied from the sibling folders for reference |
| `tests/` | Plumbing tests (fusion logic, tile-level view, scorer metrics, clear messages without data) |
| `EVALUATION_PROTOCOL.md`, `configs/eval.yaml` | Scoring rules and the threshold grid |

## Three views of the same test tiles
With one class, per-class macro and micro are the same number, so the only macro averages that exist here are over tiles and over zoom levels:

* **Box level** (micro: every box pooled): AP50, weighted AP50 (empty-tile false positives counted `neg_scale` times inside the precision-recall curve, so AP50 and F1 describe the same tile population), P, R, F1. What the protocol reports.
* **Tile level** (macro over tiles): a tile counts as detected if any box clears the threshold; P, R, F1 with the empty-tile re-weighting. The "does this tile hold a panel" view an fAIr user gets.
* **Macro over zooms**: mean of the per-zoom box AP50, box F1 and tile F1 over zoom 21, 20, 19 and 18. One number for "works at every zoom level users bring".

## Every metric in one view (test split, protocol threshold)
| Checkpoint | conf | AP50 z21 | wAP50 z21 | P | R | F1 (box) | tile P | tile R | tile F1 | AP50 z18 | F1 z18 | tile F1 z18 | macro AP50 | macro F1 | macro tile F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Client RF-DETR-S | 0.6 | 0.905 | 0.859 | 0.839 | 0.819 | 0.829 | 0.878 | 0.885 | 0.882 | 0.356 | 0.210 | 0.247 | 0.716 | 0.569 | 0.636 |
| Baseline rerun (seed control) | 0.6 | 0.899 | 0.820 | 0.806 | 0.761 | 0.783 | 0.823 | 0.856 | 0.839 | 0.395 | 0.120 | 0.150 | 0.744 | 0.568 | 0.638 |
| Zoom fine-tune | 0.6 | 0.908 | 0.848 | 0.838 | 0.810 | 0.824 | 0.879 | 0.888 | 0.883 | 0.781 | 0.593 | 0.615 | 0.868 | 0.731 | 0.771 |
| Zoom-augmented from scratch | 0.5 | 0.910 | 0.864 | 0.804 | 0.840 | 0.822 | 0.833 | 0.916 | 0.873 | 0.816 | 0.581 | 0.592 | 0.881 | 0.747 | 0.773 |
| Hard-negative fine-tune | 0.5 | 0.896 | 0.856 | 0.798 | 0.845 | 0.821 | 0.830 | 0.901 | 0.864 | 0.790 | 0.665 | 0.684 | 0.863 | 0.768 | 0.804 |
| Hard-negative fine-tune, seed 1 | 0.6 | 0.896 | 0.860 | 0.829 | 0.823 | 0.826 | 0.879 | 0.890 | 0.885 | 0.775 | 0.594 | 0.613 | 0.858 | 0.737 | 0.771 |
| RF-DETR-S online degrade, 40-ep EMA | 0.5 | 0.904 | 0.825 | 0.800 | 0.811 | 0.805 | 0.828 | 0.883 | 0.854 | 0.540 | 0.371 | 0.424 | 0.798 | 0.677 | 0.737 |
| RF-DETR-N 384 online degrade, 40-ep EMA | 0.5 | 0.907 | 0.853 | 0.804 | 0.831 | 0.817 | 0.832 | 0.914 | 0.871 | 0.541 | 0.420 | 0.465 | 0.802 | 0.707 | 0.761 |
| RF-DETR-S online degrade, corrected factors | 0.6 | 0.891 | 0.852 | 0.863 | 0.817 | 0.839 | 0.935 | 0.888 | 0.911 | 0.663 | 0.573 | 0.637 | 0.826 | 0.737 | 0.798 |
| RF-DETR-N 384 online degrade, corrected factors | 0.5 | 0.894 | 0.822 | 0.801 | 0.804 | 0.802 | 0.826 | 0.872 | 0.848 | 0.714 | 0.603 | 0.669 | 0.842 | 0.744 | 0.801 |
| DEIM-D-FINE-S 512 | 0.5 | 0.880 | 0.785 | 0.648 | 0.822 | 0.725 | 0.623 | 0.911 | 0.740 | 0.303 | 0.174 | 0.270 | 0.656 | 0.467 | 0.502 |
| YOLO11s v1 seed 0, 320 px | 0.5 | 0.863 | 0.792 | 0.830 | 0.674 | 0.744 | 0.863 | 0.773 | 0.815 | 0.422 | 0.090 | 0.127 | 0.706 | 0.499 | 0.584 |

Where each row comes from: the client checkpoint and YOLO11s from `rfdetr_s_checkpoint_review`; baseline rerun, zoom fine-tune, zoom-augmented from scratch and both hard-negative seeds from `rfdetr_zoom_degradation_training`; the four online-degradation rows from `rfdetr_online_degradation_and_nano`; DEIM from `deim_dfine_s_challenger_test`. The full table per zoom is `reports/summary_all.json`.

Reading it: at native zoom every RF-DETR checkpoint sits at box F1 0.80 to 0.84 and tile F1 0.85 to 0.91, inside one noise floor of each other, so native zoom is saturated for this recipe family. The spread is all at coarse zoom and therefore in the macro columns: macro box F1 goes 0.57 (client) to 0.77 (hard-negative fine-tune) and macro tile F1 0.64 to 0.80, while DEIM and YOLO11s v1 are the bottom two on every macro column. The hard-negative fine-tune wins both macro F1 columns; the from-scratch zoom-augmented run wins macro AP50 (ranking) by 0.02, which is above the AP noise floor and makes it the model to prefer if the deployment ever ranks or re-thresholds. The second hard-negative seed is a zoom-fine-tune-sized row (the seed check in `rfdetr_zoom_degradation_training`), and the online-degradation rows sit between the client model and the fine-tunes: with the wrong Downscale factors their augmentation stopped at zoom 19; with the factors corrected they reach zoom 18 at the operating point (F1 0.57 to 0.60, two false positives) but not on ranking (AP50 0.66 to 0.71 against 0.78 to 0.82).

## Inference-side check 1: a zoom-aware threshold
`scripts/zoom_threshold.py`: validation is degraded like test (zoom 20, 19, 18) and the threshold is chosen three ways, then applied to the saved test predictions: the protocol rule (native validation only), one threshold per zoom from validation degraded to that zoom, and one pooled threshold from native plus degraded validation together. Grid: the protocol's plus 0.75 to 0.9, because the coarse-zoom optimum sat on the protocol ceiling (0.7) in a first pass. Only the threshold changes, so AP50 is untouched.

| Checkpoint, rule | conf z21 / z18 | F1 z21 | FP boxes z21 | F1 z19 | F1 z18 | P z18 | R z18 | FP boxes z18 |
|---|---|---|---|---|---|---|---|---|
| Zoom fine-tune, protocol | 0.6 / 0.6 | 0.824 | 2 | 0.714 | 0.593 | 0.65 | 0.54 | 7 |
| Zoom fine-tune, per zoom | 0.6 / 0.7 | 0.824 | 2 | 0.714 | 0.558 | 0.73 | 0.45 | 4 |
| Zoom fine-tune, pooled | 0.7 | 0.798 | 2 | 0.697 | 0.558 | 0.73 | 0.45 | 4 |
| Zoom-augmented, protocol | 0.5 / 0.5 | 0.822 | 3 | 0.756 | 0.581 | 0.51 | 0.68 | 16 |
| Zoom-augmented, per zoom | 0.5 / 0.8 | 0.822 | 3 | 0.722 | 0.506 | 0.72 | 0.39 | 4 |
| Zoom-augmented, pooled | 0.8 | 0.665 | 1 | 0.660 | 0.506 | 0.72 | 0.39 | 4 |
| Client, protocol | 0.6 / 0.6 | 0.829 | 2 | 0.500 | 0.210 | 0.99 | 0.12 | 0 |
| Client, per zoom | 0.6 / 0.2 | 0.829 | 2 | 0.659 | 0.359 | 0.54 | 0.27 | 3 |
| Hard-negative fine-tune, any rule | 0.5 / 0.5 | 0.821 | 3 | 0.754 | 0.665 | 0.72 | 0.62 | 5 |

The four reports are in `reports/` (`zoom_threshold_{client,zoomft,zoomaug,hardneg}.json`); the rows above are read from them.

**Verdict: not an improvement for the trained models, and a warning about validation.** The per-zoom threshold does cut the empty-tile false positives at zoom 18 (7 to 4, 16 to 4), but it buys that with recall and test F1 falls (0.593 to 0.558, 0.581 to 0.506). The threshold that degraded validation prefers is too high for test: validation has 141 positive tiles, and at zoom 18 only part of them are detectable, so its F1 curve is flat and noisy at the top and the argmax is unreliable. A first pass with the grid capped at 0.7 had shown +0.05 F1 for the zoom-augmented model; the extended grid moved its choice to 0.8 and the gain disappeared, which is the clearest sign the choice is noise. One pooled threshold for all zooms is worse still (native F1 0.824 to 0.798, 0.822 to 0.665).

Two useful facts come out anyway. The client checkpoint was badly thresholded at coarse zoom (zoom 19 F1 0.50 to 0.66, zoom 18 0.21 to 0.36 with a per-zoom threshold), but even re-thresholded it stays far below any zoom-trained model, so the training fix is the real one. And the hard-negative fine-tune chooses 0.5 at every zoom under every rule: its scores are already calibrated across zooms, so it needs no zoom-aware thresholding at all, which matters for a deployment that may not know the zoom level.

## Inference-side check 2: fusion of the two coarse-zoom models
`scripts/fuse_preds.py`: the saved predictions of the zoom fine-tune and the from-scratch zoom-augmented run are clustered per tile at IoU 0.55; each cluster keeps one box per model (its best member) and gets the mean of the two models' scores, so a box only one model found keeps half its score. Threshold chosen on fused native validation (0.5). No GPU, but 2x inference in deployment.

| | AP50 z21 | F1 z21 | FP boxes z21 | AP50 z19 | AP50 z18 | z18 weighted | F1 z18 | FP boxes z18 |
|---|---|---|---|---|---|---|---|---|
| Zoom fine-tune alone | 0.908 | 0.824 | 2 | 0.877 | 0.781 | 0.586 | 0.593 | 7 |
| Zoom-augmented alone | 0.910 | 0.822 | 3 | 0.887 | 0.816 | 0.637 | 0.581 | 16 |
| **Fusion of the two** | **0.922** | 0.824 | 3 | **0.899** | **0.831** | **0.644** | **0.605** | 13 |

**Verdict: a small, consistent gain in ranking, nothing at the operating point.** AP50 rises by 0.012 to 0.015 at every zoom, which is exactly the size of the noise floor, and F1 does not move (0.824 and 0.605). The fused model inherits the false positives of both parents (13 boxes at zoom 18). Not worth doubling the inference cost on its own; it becomes interesting only as the top of a stack with a better threshold rule, which check 1 did not find.

A first version of this script summed every member of a cluster; RF-DETR emits several near-duplicate low-score boxes per object, so that inflated the fused scores and made the fusion look worse than either model (zoom 18 F1 0.521, 26 false positives). Worth knowing before fusing DETR outputs with any off-the-shelf weighted-box-fusion code.

## What else could move the result, ranked against the noise floor
The honest target left is coarse zoom (zoom 18 F1 0.59 to 0.67, 5 to 16 false positives on 577 empty tiles). An idea is worth GPU time only if it can plausibly clear 0.01 AP50 / 0.05 F1.

| # | Idea | Cost | Why it could clear the bar | Status |
|---|---|---|---|---|
| A | Zoom-aware threshold: choose the confidence on degraded validation tiles (per zoom, or one pooled threshold) | none | the protocol threshold never saw a coarse false positive; at zoom 18 precision is 0.51 to 0.65 so the operating point is clearly off | run: no gain (check 1) |
| B | Fuse the fine-tune and the from-scratch zoom-augmented model | 2x inference | the two were trained differently; where they disagree on empty tiles the fused score halves | run: +0.01 AP50 only (check 2) |
| C | Hard-negative fine-tune: every empty training tile also shown degraded, 2 epochs from the candidate | 1 h | the fine-tune set degraded only one negative in three; the zoom 18 false positives are the one failure it was not shown | run: +0.07 F1 at zoom 18 on seed 0, not on seed 1 (`rfdetr_zoom_degradation_training`) |
| D | Online zoom degradation instead of offline copies, with a long EMA schedule | 4 to 5 h per run | a fresh draw every epoch; recipe from the literature pass | run: matches the offline copies at the operating point, not on ranking (`rfdetr_online_degradation_and_nano`) |
| E | A detector with a different recipe (DEIM-D-FINE-S: mosaic + mixup, a quarter of the FLOPs) | 5 h | the one published recipe with a plausible above-noise effect here | run: out (`deim_dfine_s_challenger_test`) |
| F | Second seed of the zoom-augmented from-scratch run | 4 h | not an improvement, but it decides whether 0.816 against 0.781 at zoom 18 is real | not run |
| G | Real zoom 18 / 19 imagery instead of synthetic degradation (the coarser OAM tiles of the same footprints) | 1 day | our degradation is the evaluator's own; a model tuned on it is tuned to the test. Real coarse tiles would tell whether the gain transfers | not run |
| H | Neighbour-tile context at inference (the tile plus a 64 px halo from its neighbours) | 1 day | removes the edge-fragment problem at its source instead of rewarding fragment recovery; needs neighbour tiles and label merging | not run |
| I | Train at 640 px or RF-DETR-M | 6 to 8 h | more capacity or finer features; the inference-size sweep says the objects are already found, so the expected gain is under the bar | not run |
| J | Flip test-time augmentation | 2x inference | published gains 0.005 to 0.01 AP; under the bar | not run |
| K | EfficientNet tile classifier as a second-stage filter on the boxes | 2x inference | could remove empty-tile false positives, but it was trained on native tiles only | not run; the hard-negative fine-tune left 5 false positives on 577 empty zoom 18 tiles, little to clean |

## Literature check: recipes and other models
A research pass over the DETR-family papers and repos (RF-DETR, RT-DETRv2, D-FINE, DEIM, LW-DETR, DN-DETR), the small-object augmentation literature, detector calibration, and metric conventions. Every COCO gain below was measured on 118k images and 72 to 120 epochs; fine-tuning on 2,212 positive tiles compresses it, and our floor is 0.01 AP50 / 0.05 F1.

**Recipe changes, ranked by plausible effect here**

| # | Change | Measured where | Our estimate | Cost | Outcome |
|---|---|---|---|---|---|
| 1 | Dense one-to-one matching: mosaic + mixup for the first half of training (DEIM) | COCO +0.8 AP at 12 to 24 epochs; CrowdHuman small +4.2 | +0.01 to 0.02 AP50 native (inside noise), possibly more at zoom 18; the premise (3.5 boxes per positive tile, 74% empty) is exactly ours | none, but rfdetr has no mosaic; native in DEIM configs | tried as DEIM-D-FINE-S: out |
| 2 | Online zoom degradation (Albumentations Downscale, fresh draw every epoch) instead of offline copies | mechanism only (RT-DETRv2 zoom-out/crop, multi-scale robustness) | equal or slightly better zoom 18 than offline copies; below noise at native | none (CPU augmentation) | tried: equal at the operating point, worse on ranking |
| 3 | Longer schedule with EMA-based early stopping (rfdetr docs: 30 to 50 epochs for 2k to 10k images) | LW-DETR +0.7 AP | 0 to +0.02 AP50, mostly variance reduction; our runs stop at epoch 2 to 5 on a 141-positive validation signal | 2 to 3x run time | tried: the model is done by epoch 5 without degradation, 14 with it; native gain inside noise |
| 4 | Lower encoder lr or stronger layer decay | RT-DETRv2 scale-adaptive lrs; docs for <1k images | inside noise | none | not run; confounds the schedule test |
| 5 | Fewer queries (300 to 100) | RF-DETR paper: optimum on sparse datasets; dropping the 100 lowest-confidence queries barely changes accuracy | 0 AP, smaller decoder cost on CPU | query embeddings re-initialise | for the ONNX / latency step, not accuracy |
| 6 | Matchability-aware loss in place of IoU-aware BCE | COCO +0.3 to 0.4 AP | below noise | not an rfdetr flag | no |
| 7 | Copy-paste oversampling of small objects | COCO small +7% relative (Mask R-CNN) | our small boxes are edge fragments, not small panels; unrealistic context risk | custom dataset wrapper | no |
| 8 | Denoising queries (DN / CDN) | +1.9 AP from scratch | convergence aid; below noise for fine-tuning | not in RF-DETR | no |

Already in the client recipe: group DETR (13 groups), IoU-aware BCE, EMA, per-batch multi-scale with expanded scales, scale jitter (resize, crop, resize: already makes edge fragments), H/V flips. Resolution above 512 buys nothing on a 256 px source (the inference-size sweep in `rfdetr_s_checkpoint_review` agrees).

**Other models.** Filter: Apache or MIT, trains in 6 GB at 512 px, maintained, and ideally measured on aerial small objects (VisDrone, AI-TOD, DOTA).

| Model | Params | GFLOPs at 512 (approx.) | COCO AP | Licence | Fits 6 GB | Why / why not |
|---|---|---|---|---|---|---|
| **DEIM-D-FINE-S** (HGNetv2) | 10M | 16 | 49.0 | Apache-2.0 | yes | the only one bundling recipe 1; 3.7x fewer FLOPs than RF-DETR-S (60); +1.4 AP over RT-DETR-R18 on VisDrone. Tried: out |
| **RF-DETR-N** | 30.5M | 32 at 384 | 48.0 | Apache-2.0 | yes | same DINOv2 backbone, half the FLOPs; in our framework already. Tried: the latency candidate |
| D-FINE-S / M | 10M / 19M | 16 / 37 | 48.5 / 52.3 | Apache-2.0 | S yes, M at batch 2 | DEIM is D-FINE plus recipe 1, so covered by the first row |
| RT-DETRv2-S | 20M | 38 | 48.1 | Apache-2.0 | batch 2 | 21.9 AP on VisDrone (R18); superseded by D-FINE |
| LW-DETR-S/T | 15M / 12M | 11 / 7 | 48.0 / 42.6 | Apache-2.0 | yes | repo stale (PyTorch 1.13, no custom-data guide) |
| RTMDet-tiny/s | 5M / 9M | 5 / 9 | 41.0 / 44.6 | Apache-2.0 | yes | MMDetection stale since Jan 2024; mmcv on Windows is a day of pain |

Excluded with reasons: RF-DETR-M/L (same backbone as S, the gain is resolution, which a 256 px source cannot use; 6 GB marginal); DEIMv2 (non-commercial licence); YOLO26 / YOLO-NAS (AGPL / non-commercial weights); Dome-DETR (Apache, strong on AI-TOD, but 164+ GFLOPs and multi-GPU training); DAMO-YOLO, PP-YOLOE, YOLOX (unmaintained or not PyTorch).

**Calibration.** Class-wise Platt scaling on the logit with IoU as target (Kuzucu et al., ECCV 2024) fixes DETR calibration with two parameters and leaves AP unchanged, but the same paper shows calibrators fitted off-domain transfer poorly: a zoom 21 calibrator is not valid at zoom 18. That is the check 1 finding from the other side, and the hard-negative fine-tune (one threshold at every zoom) is the practical answer. Calibration is monotone and cannot repair ranking failures, which is also what the fusion result says.

**Micro and macro.** Classification micro pools TP/FP/FN; macro averages per class (sklearn). COCO pools detections across images within a class (micro over images) and averages over classes (macro). RF100-VL averages per dataset (macro over domains). With one class, per-class macro equals micro, so the literature-consistent macro views for us are exactly the two in the table above: macro over zoom levels (the RF100-VL convention, applied to zooms) and tile-level presence P/R/F1. One addition worth making in the final report: score edge fragments (<16 px, touching the border) both counted and as ignore regions (COCO iscrowd-style), since they are an artefact of tiling and not of the imagery.

Sources: RF-DETR paper arXiv 2511.09554 and docs (rfdetr.roboflow.com: training-parameters, advanced, train_config, augmentations); DEIM arXiv 2412.04234 and github.com/ShihuaHuang95/DEIM; D-FINE arXiv 2410.13842; RT-DETRv2 arXiv 2407.17140; LW-DETR arXiv 2406.03459; DN-DETR arXiv 2203.01305; copy-paste for small objects arXiv 1902.07296; detector calibration Kuzucu et al. arXiv 2405.20459, Cal-DETR arXiv 2311.03570; micro/macro: sklearn model_evaluation, Opitz & Burst arXiv 1911.03347, RF100-VL arXiv 2505.20612; VisDrone comparisons arXiv 2601.18597, 2607.05176. Items not verifiable (a thesis behind bot protection; rfdetr source defaults read from docs, not code) are marked as estimates above.

## Selection on validation
Validation (935 tiles, 141 with panels, 794 sampled empty tiles, `neg_scale` 23.2) scored at every zoom like test, at the confidence chosen on native-zoom validation; false-positive boxes are counted on the 794 empty validation tiles. The `val` block of every report holds these numbers next to the `test` block.

| Checkpoint | conf | val AP50 z21 | val F1 z21 | FP boxes z21 | val AP50 z19 | val F1 z19 | FP boxes z19 | val AP50 z18 | val F1 z18 | FP boxes z18 | test AP50 z18 | test F1 z18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Client RF-DETR-S | 0.6 | 0.817 | 0.650 | 4 | 0.622 | 0.345 | 1 | 0.264 | 0.119 | 0 | 0.356 | 0.210 |
| Baseline rerun (seed control) | 0.6 | 0.822 | 0.624 | 4 | 0.689 | 0.447 | 0 | 0.305 | 0.027 | 0 | 0.395 | 0.120 |
| Zoom fine-tune | 0.6 | 0.818 | 0.625 | 5 | 0.756 | 0.504 | 7 | 0.601 | 0.292 | 10 | 0.781 | 0.593 |
| Zoom-augmented from scratch | 0.5 | 0.822 | 0.624 | 6 | 0.780 | 0.497 | 11 | 0.663 | 0.258 | 26 | 0.816 | 0.581 |
| Hard-negative fine-tune | 0.5 | 0.813 | 0.673 | 4 | 0.765 | 0.517 | 8 | 0.631 | 0.390 | 7 | 0.790 | 0.665 |
| Hard-negative fine-tune, seed 1 | 0.6 | 0.815 | 0.661 | 4 | 0.758 | 0.508 | 7 | 0.624 | 0.330 | 10 | 0.775 | 0.594 |
| RF-DETR-S online degrade, 40-ep EMA | 0.5 | 0.830 | 0.690 | 3 | 0.764 | 0.602 | 2 | 0.399 | 0.230 | 0 | 0.540 | 0.371 |
| RF-DETR-N 384 online degrade, 40-ep EMA | 0.5 | 0.815 | 0.601 | 6 | 0.761 | 0.550 | 5 | 0.391 | 0.249 | 1 | 0.541 | 0.420 |
| RF-DETR-S online degrade, corrected factors | 0.6 | 0.830 | 0.691 | 3 | 0.772 | 0.591 | 4 | 0.574 | 0.418 | 3 | 0.663 | 0.573 |
| RF-DETR-N 384 online degrade, corrected factors | 0.5 | 0.812 | 0.664 | 4 | 0.775 | 0.646 | 3 | 0.559 | 0.249 | 11 | 0.714 | 0.603 |
| DEIM-D-FINE-S 512 | 0.5 | 0.817 | 0.608 | 6 | 0.434 | 0.204 | 21 | 0.229 | 0.086 | 2 | 0.303 | 0.174 |
| YOLO11s v1 seed 0, 320 px | 0.5 | 0.765 | 0.672 | 2 | 0.549 | 0.311 | 0 | 0.265 | 0.018 | 0 | 0.422 | 0.090 |

The decision below is taken on these validation columns and then checked against the test table above; the two agree on every point that matters. On validation the hard-negative fine-tune (seed 0) has the best F1 at native zoom (0.673), zoom 19 (0.517) and zoom 18 (0.390) among the degraded-copy checkpoints, the zoom-augmented from-scratch run has the best zoom 18 AP50 (0.663) with the most false-positive boxes (26), the corrected online S run has the best native F1 of all (0.691) and the best zoom 18 F1 (0.418) but a lower zoom 18 AP50 (0.574), the first online pair never reaches zoom 18 (0.39 to 0.40), DEIM ties on native AP50 and loses on everything else, and YOLO11s is below every RF-DETR row at native zoom (validation AP50 0.765) and detects almost nothing at zoom 18 (recall 0.009). Native validation AP50 sits at 0.81 to 0.83 for every RF-DETR checkpoint, the saturation the test table shows too. Validation has 141 positive tiles against 383 on test, so its coarse-zoom F1 moves by several hundredths per false-positive box; differences under about 0.05 F1 there are read as ties, and the corrected online N run's zoom 18 F1 (0.249 with 11 false positives) is such a case.

## Decision
* **Ship: the hard-negative fine-tune, seed 0** (`rfdetr_zoom_degradation_training`, run `zoomft_hardneg`), the best validation F1 at every zoom among the degraded-copy checkpoints; on test: zoom 18 F1 0.665 against the client's 0.210, zoom 19 F1 0.754, five false positives on 577 empty zoom 18 tiles, native F1 unchanged at 0.821, and one threshold (0.5) serves every zoom. One to two hours of fine-tuning from the client checkpoint reproduce the family. The second seed confirmed the native side (AP50 0.896 on both seeds, F1 0.821 / 0.826, 2 to 3 false-positive boxes) but not the coarse margin: seed 1 lands on the plain zoom fine-tune (zoom 18 F1 0.594 against 0.593), so the three fine-tune checkpoints are one family inside seed noise at coarse zoom, and seed 0 ships as the best single row of the table, not as a proven step over the plain fine-tune. **Fallback: the plain zoom fine-tune** (`zoomft_from_client`), which keeps the client's native operating point exactly.
* **If the deployment ranks or re-thresholds: the zoom-augmented from-scratch run** (`rfdetr_s_512_zoomaug`), the best validation AP50 at zoom 18 (0.663); on test macro AP50 0.881, the best ranking at every zoom, at the price of 16 false positives at zoom 18 at its threshold. A second seed (4 hours) is the next thing to buy if its AP50 lead is to be claimed.
* **If CPU latency decides: RF-DETR-N at 384 px.** It matches S at native zoom (AP50 0.894 to 0.907, F1 0.80 to 0.82) at 9.6 to 10.2 against 17.9 ms per tile on the GPU, and the corrected online-degradation checkpoint (`rfdetr_online_degradation_and_nano`, run `rfdetr_n_384_online40_fix`) is usable as it stands: zoom 18 F1 0.603 with two false positives and one threshold (0.5) at every zoom. The checkpoint still worth building is RF-DETR-N fine-tuned on the hard-negative copies, the recipe that gave S its best coarse-zoom row (about 40 minutes), then ONNX export for the CPU number.
* **Out, with the reason.** DEIM-D-FINE-S: 0.025 AP50 and 0.10 F1 under RF-DETR-S at native zoom (precision loss), worse at every coarse zoom, 1.46x faster on CPU (209 against 306 ms per tile in eager PyTorch), not the 3.7x the FLOP count promised. YOLO11s v1: last on every macro column, small-box recall 0.05. Zoom-aware thresholds and fusion: no gain at the operating point; fusion buys 0.01 AP50 for twice the inference. Inference size, SAHI tiling and long schedules: inside the noise floor; the model is done by epoch 5.
* **For the final report.** Rename the "recall under 16 px" headline: it is recall on panel fragments cut by the tile edge (85 of the 86 small test boxes touch an edge), not detection of small panels. The honest small-panel test is zoom 19 and 18, and there nobody is good yet. Report nothing under the noise floor as a difference: 0.01 AP50, 0.05 F1, 0.2 on the under-16 px band at native zoom, about 0.07 F1 and 0.015 AP50 at zoom 18.

## Run
```bash
pip install -r requirements.txt                       # after torch and torchvision for your GPU
python -m pytest tests -q
python scripts/convert_yolo_to_coco.py --src data/yolo_freetown --dst data/coco_freetown      # the staged YOLO Freetown split from the dataset conversion task
python scripts/summary_all.py                         # needs reports/preds_*.json (not committed, available on request); CPU, a few minutes
python scripts/zoom_threshold.py --weights weights/zoomft_hardneg_checkpoint_best_total.pth --test-preds reports/preds_zoomft_hardneg.json --out reports/zoom_threshold_hardneg.json   # GPU; same for the client checkpoint, the zoom fine-tune and the zoom-augmented run
python scripts/fuse_preds.py --preds reports/preds_zoomft_from_client_512.json reports/preds_rfdetr_s_512_zoomaug.json --out reports/fusion_zoomft_zoomaug.json
```
Every script stops with a message naming the missing input when the dataset, a prediction file or a checkpoint is not there. Never run the GPU scripts beside a training job on a 6 GB card.

Not included: the raw dataset and the converted tiles (rebuilt by the conversion scripts), the prediction files `reports/preds_*.json` (15 files of 113 to 137 MB) and the checkpoints (127 MB each, 165 MB for DEIM), not committed because of their size; available on request, or rebuilt with the commands above of the sibling folders. The slide deck of all the detector trials is available on request.
