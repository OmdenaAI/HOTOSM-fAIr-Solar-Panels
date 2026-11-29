# Solar Panels: RF-DETR-S zoom-degradation training (fine-tune, from scratch, hard negatives, seeds)

Question: the client's RF-DETR-S checkpoint holds AP50 0.905 at native zoom (z21) and collapses at zoom 18 (AP50 0.356, F1 0.210), the coarsest imagery fAIr users bring. Can training on zoom-degraded copies of the training tiles fix the coarse zooms without losing native zoom, and how big is the seed noise the comparison has to clear?

Five RF-DETR-S runs, all scored under `EVALUATION_PROTOCOL.md` (confidence chosen on native-zoom validation, test split scored once at z21 to z18, empty tiles re-weighted with the manifest `neg_scale`; the review of the client checkpoint itself is the `rfdetr_s_checkpoint_review` task):

| Run | Start | Data | Recipe |
|---|---|---|---|
| `zoomft_from_client` | client checkpoint | fine-tune set (8,720 tiles) | 4 epochs, lr 2e-5, every epoch run, best kept by validation mAP |
| `rfdetr_s_512_s0_local` | COCO base weights | native set (8,657 tiles) | the client's recipe (lr 1e-4, 20 epochs, patience 5, EMA): the seed and machine control |
| `rfdetr_s_512_zoomaug` | COCO base weights | zoom-augmented set (13,017 tiles) | the client's recipe |
| `zoomft_hardneg` | `zoomft_from_client` | hard-negative set (17,314 tiles) | 2 epochs, lr 2e-5, seed 0 |
| `zoomft_hardneg_s1` | `zoomft_from_client` | hard-negative set | same, seed 1 |

The three training sets come from `scripts/build_zoom_aug.py`: a degraded copy is the tile downsampled by 2, 4 or 8 with Lanczos and resized back to 256 px with bicubic, exactly the evaluator's degradation, with the zoom step assigned round-robin so z20, z19 and z18 get a third of the copies each; boxes are unchanged. Validation and test are copied untouched.

| Set | Flags | Content |
|---|---|---|
| zoom-augmented, `data/coco_freetown_zoomaug` | defaults | every train tile, one degraded copy of every positive tile, one empty tile in three degraded |
| fine-tune, `data/coco_freetown_zoomft` | `--neg-every 3 --keep-native-neg-every 3` | every positive tile plus its degraded copy, one native empty tile in three, one degraded empty tile in three |
| hard-negative, `data/coco_freetown_hardneg` | `--neg-every 1 --keep-native-neg-every 1` | the zoom-augmented set plus a degraded copy of every empty train tile (4,300 more empties at coarse zoom) |

Training uses `scripts/train_rfdetr.py`: the client's run configuration (`weights/rfdetr_s_512_s0_client_config.json`) with batch 4 and gradient accumulation 4 so the model fits a 6 GB GPU, test never run by the trainer. One job at a time on that GPU: scoring beside a training run oversubscribes the memory (3.1 to 0.5 iterations per second, then a CUDA crash).

## What is here
| Path | Content |
|---|---|
| `scripts/convert_yolo_to_coco.py` | Rewrites the staged YOLO Freetown split into the COCO layout the trainer reads (same tiles, same sampled empty tiles, same manifest) |
| `scripts/build_zoom_aug.py` | Builds the three training sets above from `data/coco_freetown` |
| `scripts/train_rfdetr.py` | Training with the client's recipe; `--init` for a fine-tune, `--epochs`, `--lr`, `--seed`, `--no-early-stop`, `--smoke` (1 epoch on 64 tiles) |
| `scripts/evaluate_rfdetr.py` | Protocol scoring of a checkpoint; `--save-preds` keeps the raw predictions for the comparison task |
| `scripts/validation_by_zoom.py` | Adds the validation-at-every-zoom block (`val`) and the split-count check (`splits`) to an older report, reusing its confidence and inference size |
| `scripts/run_zoom_training.sh` | The five runs in order, each scored right after training |
| `reports/eval_<run>.json` | One report per checkpoint: the split counts checked against the manifest (`splits`), the chosen confidence, the validation block at every zoom (`val`) and the test block (`test`), each zoom with AP50, weighted AP50, P, R, F1, recall by size, false boxes on empty tiles and ms per tile; `eval_client_512.json` is the client checkpoint rescored here |
| `runs/<run>/` | `metrics.csv` (per-epoch losses and validation mAP), `train_config_requested.json` (what was asked), `training_config.json` (what rfdetr ran) |
| `tests/` | Plumbing tests: scorer metrics, degradation geometry, the augmentation builder on a synthetic set, clear messages without data |
| `EVALUATION_PROTOCOL.md` | Scoring rules |

## Results on the Freetown test split (960 tiles, 383 with panels, 657 boxes, 577 empty)

The five checkpoints in one table (confidence chosen on native-zoom validation; "FP boxes" counts false-positive boxes on the 577 empty tiles at that confidence, which the protocol weights 23.5 times in precision and F1; best epoch by validation mAP of the EMA model):

| Checkpoint | conf | AP50 z21 | F1 z21 | AP50 z18 | F1 z18 | R <16 px z21 | FP boxes z21 | FP boxes z18 | best / last epoch | time |
|---|---|---|---|---|---|---|---|---|---|---|
| Zoom fine-tune | 0.6 | 0.908 | 0.824 | 0.781 | 0.593 | 0.42 | 2 | 7 | 1 / 4 | 1 h 07 |
| Baseline, client recipe here | 0.6 | 0.899 | 0.783 | 0.395 | 0.120 | 0.29 | 3 | 0 | 2 / 7 | 1 h 30 |
| Zoom-augmented from scratch | 0.5 | 0.910 | 0.822 | 0.816 | 0.581 | 0.49 | 3 | 16 | 4 / 9 | 3 h 50 |
| Hard-negative fine-tune, seed 0 | 0.5 | 0.896 | 0.821 | 0.790 | 0.665 | 0.48 | 3 | 5 | 1 / 2 | 2 h 36 (GPU shared; 51 min alone) |
| Hard-negative fine-tune, seed 1 | 0.6 | 0.896 | 0.826 | 0.775 | 0.594 | 0.40 | 2 | 8 | 1 / 2 | 51 min |

The client checkpoint, rescored here as the reference row, sits at AP50 0.905 / F1 0.829 at z21 and 0.356 / 0.210 at z18. The two tables below break the same numbers down.

Native zoom (z21). "FP boxes" counts false-positive boxes on the 577 empty tiles at the chosen confidence; the protocol weights each of them 23.5 times in precision and F1.

| Checkpoint | conf | val F1 | AP50 | weighted AP50 | P | R | F1 | R <16 px | FP boxes | best / last epoch | time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Client (their machine) | 0.6 | 0.650 | 0.905 | 0.859 | 0.84 | 0.82 | 0.829 | 0.47 | 2 | 12 / 20 | - |
| Baseline, client recipe here | 0.6 | 0.624 | 0.899 | 0.820 | 0.81 | 0.76 | 0.783 | 0.29 | 3 | 2 / 7 | 1 h 30 |
| Zoom fine-tune | 0.6 | 0.625 | 0.908 | 0.848 | 0.84 | 0.81 | 0.824 | 0.42 | 2 | 1 / 4 | 1 h 07 |
| Zoom-augmented from scratch | 0.5 | 0.624 | 0.910 | 0.864 | 0.80 | 0.84 | 0.822 | 0.49 | 3 | 4 / 9 | 3 h 50 |
| Hard-negative fine-tune, seed 0 | 0.5 | 0.673 | 0.896 | 0.856 | 0.80 | 0.84 | 0.821 | 0.48 | 3 | 1 / 2 | 2 h 36 (GPU shared; 51 min alone) |
| Hard-negative fine-tune, seed 1 | 0.6 | 0.661 | 0.896 | 0.860 | 0.83 | 0.82 | 0.826 | 0.40 | 2 | 1 / 2 | 51 min |

Every zoom, AP50 and F1 at the native-zoom confidence, false-positive boxes on the empty tiles at z18:

| Checkpoint | AP50 z21 / z20 / z19 / z18 | weighted AP50 z18 | F1 z21 / z20 / z19 / z18 | P z18 | R z18 | FP boxes z18 |
|---|---|---|---|---|---|---|
| Client | 0.905 / 0.880 / 0.723 / 0.356 | 0.320 | 0.829 / 0.736 / 0.500 / 0.210 | 0.99 | 0.12 | 0 |
| Baseline, client recipe here | 0.899 / 0.891 / 0.788 / 0.395 | 0.351 | 0.783 / 0.783 / 0.587 / 0.120 | 1.00 | 0.06 | 0 |
| Zoom fine-tune | 0.908 / 0.906 / 0.877 / 0.781 | 0.586 | 0.824 / 0.796 / 0.714 / 0.593 | 0.65 | 0.54 | 7 |
| Zoom-augmented from scratch | 0.910 / 0.911 / 0.887 / **0.816** | 0.637 | 0.822 / 0.830 / 0.756 / 0.581 | 0.51 | 0.68 | 16 |
| Hard-negative fine-tune, seed 0 | 0.896 / 0.895 / 0.870 / 0.790 | **0.668** | 0.821 / 0.833 / 0.754 / **0.665** | 0.72 | 0.62 | 5 |
| Hard-negative fine-tune, seed 1 | 0.896 / 0.894 / 0.868 / 0.775 | 0.608 | 0.826 / 0.799 / 0.729 / 0.594 | 0.62 | 0.57 | 8 |

Validation mAP50-95 (EMA model) per epoch is in `runs/<run>/metrics.csv`; the fine-tunes peak on their first epoch (0.541 then 0.535, 0.528, 0.523 for the zoom fine-tune), the from-scratch runs at epoch 2 (baseline) and 4 (zoom-augmented), after which early stopping ended them at 7 and 9 epochs; the client's own best epoch was 12 of 20.

## Noise floor
The baseline run is the seed study the client checkpoint did not have: same recipe, same data, different machine and seed. AP50 moves by 0.006, but F1 by 0.046, recall on boxes under 16 px by 0.18 and the empty-tile false positives from 2 to 3 boxes. The two hard-negative seeds add the coarse-zoom side: z18 F1 0.665 against 0.594, z18 AP50 0.790 against 0.775. The floor is therefore about 0.01 AP50, 0.05 F1 and 0.2 on the under-16 px band at native zoom, and about 0.015 AP50 and 0.07 F1 at z18. Nothing smaller is reported as a difference in this or the sibling tasks.

## Findings
* **The coarse-zoom gain is large and repeatable.** Every checkpoint trained on degraded copies takes z18 AP50 from 0.36 to 0.78 or better and z18 F1 from 0.21 to 0.59 or better, and z19 AP50 from 0.72 to 0.87 or better, with native zoom unchanged (AP50 0.896 to 0.910, F1 0.82 to 0.83, 2 or 3 false-positive boxes: all inside the floor). One hour of fine-tuning the client checkpoint is enough.
* **The gain costs false positives on empty coarse tiles.** The client model made none at z18 because it detected almost nothing there (recall 0.12). The fine-tune makes 7 boxes on the 577 empty tiles, the from-scratch run 16, the hard-negative fine-tunes 5 and 8. The confidence is chosen on native-zoom validation, where these false positives never appear.
* **From scratch on the zoom-augmented set wins the ranking metric, not the operating point.** z18 AP50 0.816 against 0.781 for the fine-tune (weighted 0.637 against 0.586), but z18 precision 0.51 against 0.65 and 16 false-positive boxes, so z18 F1 is no better (0.581 against 0.593). It is the checkpoint to prefer if the deployment ranks or re-thresholds.
* **Degraded empty tiles were the cheapest unused signal.** Showing the fine-tune 4,300 more of them (seed 0) took z18 F1 from 0.593 to 0.665 (+0.07, above the 0.05 floor), false positives from 7 to 5, z18 precision from 0.65 to 0.72 with recall also up (0.54 to 0.62), and gave the best weighted z18 AP50 of any checkpoint (0.668). Native F1 is unchanged (0.821); native AP50 is 0.012 under the client's and one false-positive box higher, inside the floor but in the wrong direction.
* **The second seed confirms the native side and not the coarse margin.** Both seeds give AP50 0.896 and F1 0.821 / 0.826 with 2 to 3 false-positive boxes. At z18 seed 1 lands on the plain fine-tune (F1 0.594 against 0.593, 8 false positives against 7), so the +0.07 of seed 0 is one seed in two, and the three fine-tune checkpoints are not separable from each other at coarse zoom.
* **Small boxes.** Recall under 16 px at z21 stays at 0.40 to 0.49 for every run (0.29 for the baseline), and those boxes are panel fragments cut by the tile edge (`rfdetr_s_checkpoint_review`). At z18 the degraded-copy models find 10 to 20 % of them and 60 to 70 % of the 16 to 32 px boxes where the client model finds none.

## Selection on validation
Validation (935 tiles, 141 with panels, 794 sampled empty tiles, `neg_scale` 23.2) scored at every zoom like test, at the confidence chosen on native-zoom validation; false-positive boxes are counted on the 794 empty validation tiles. The `val` block of every report holds these numbers next to the `test` block.

| Checkpoint | conf | val AP50 z21 | val F1 z21 | FP boxes z21 | val AP50 z19 | val F1 z19 | FP boxes z19 | val AP50 z18 | val F1 z18 | FP boxes z18 | test AP50 z18 | test F1 z18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Client | 0.6 | 0.817 | 0.650 | 4 | 0.622 | 0.345 | 1 | 0.264 | 0.119 | 0 | 0.356 | 0.210 |
| Baseline, client recipe here | 0.6 | 0.822 | 0.624 | 4 | 0.689 | 0.447 | 0 | 0.305 | 0.027 | 0 | 0.395 | 0.120 |
| Zoom fine-tune | 0.6 | 0.818 | 0.625 | 5 | 0.756 | 0.504 | 7 | 0.601 | 0.292 | 10 | 0.781 | 0.593 |
| Zoom-augmented from scratch | 0.5 | 0.822 | 0.624 | 6 | 0.780 | 0.497 | 11 | 0.663 | 0.258 | 26 | 0.816 | 0.581 |
| Hard-negative fine-tune, seed 0 | 0.5 | 0.813 | 0.673 | 4 | 0.765 | 0.517 | 8 | 0.631 | 0.390 | 7 | 0.790 | 0.665 |
| Hard-negative fine-tune, seed 1 | 0.6 | 0.815 | 0.661 | 4 | 0.758 | 0.508 | 7 | 0.624 | 0.330 | 10 | 0.775 | 0.594 |

The validation ranking is the one the test split then confirms: every checkpoint trained on degraded copies lifts validation zoom 18 AP50 from 0.26 to 0.60 or better and zoom 19 from 0.62 to 0.76 or better with native zoom unchanged (AP50 0.81 to 0.82); the zoom-augmented from-scratch run has the best validation AP50 at zoom 18 (0.663) and the most false-positive boxes there (26 on 794 empty tiles), and the hard-negative fine-tune, seed 0, has the best validation F1 at native zoom (0.673), zoom 19 (0.517) and zoom 18 (0.390) with the fewest false positives of the degraded-copy family (7). The candidate below is chosen on these validation columns; the test block of each report is read once afterwards. Validation has 141 positive tiles, so its coarse-zoom F1 moves by several hundredths per box: seed 1 against seed 0 (0.330 against 0.390 at zoom 18) is the same seed spread the test split shows.

## Candidate
`runs/zoomft_hardneg/checkpoint_best_total.pth` (hard-negative fine-tune, seed 0) is the candidate: it has the best validation F1 at native zoom, zoom 19 and zoom 18 of the six checkpoints (previous section), and on the test split it is the best single row: z18 F1 0.665 against the client's 0.210, five false positives on 577 empty z18 tiles, native F1 0.821 unchanged, and one confidence (0.5) that serves every zoom. It ships as the best row of the table, not as a proven step over the plain zoom fine-tune, which is the fallback that keeps the client's native operating point exactly (confidence 0.6, 2 false-positive boxes). The final choice across all detectors is written in the `detector_comparison_and_model_choice` task.

## Run
```bash
pip install -r requirements.txt                                   # after torch and torchvision for your GPU
python -m pytest tests -q
python scripts/convert_yolo_to_coco.py --src data/yolo_freetown --dst data/coco_freetown     # the staged YOLO Freetown split (images, labels, manifest.json)
python scripts/build_zoom_aug.py --src data/coco_freetown --dst data/coco_freetown_zoomaug
python scripts/build_zoom_aug.py --src data/coco_freetown --dst data/coco_freetown_zoomft  --neg-every 3 --keep-native-neg-every 3
python scripts/build_zoom_aug.py --src data/coco_freetown --dst data/coco_freetown_hardneg --neg-every 1 --keep-native-neg-every 1
python scripts/train_rfdetr.py --data-dir data/coco_freetown --run smoke --smoke               # plumbing check, 1 epoch on 64 tiles
bash scripts/run_zoom_training.sh                                                              # the five runs, each scored after training
python scripts/evaluate_rfdetr.py --weights runs/zoomft_hardneg/checkpoint_best_total.pth --data-dir data/coco_freetown --out reports/eval_zoomft_hardneg.json --save-preds reports/preds_zoomft_hardneg.json
```
The trainer needs the COCO base weights `weights/rf-detr-small.pth` (rfdetr downloads them on first use; copy the file here so every run starts from the same weights) and the fine-tunes need the client checkpoint `weights/rfdetr_s_512_s0_client.pth`. Scripts stop with a message when the data or the weights are missing.

Not included: the datasets (rebuilt by the commands above), the checkpoints (`checkpoint_best_total.pth` of the five runs, 127 MB each, and the client checkpoint) and the raw prediction files `reports/preds_*.json` (115 to 140 MB each): not committed because of their size; available on request, or rebuilt with the commands above; the `last.ckpt` files of the runs were not kept.
