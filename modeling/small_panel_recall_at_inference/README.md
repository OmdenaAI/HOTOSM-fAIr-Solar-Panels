# Small-panel recall at inference: tiled, upsampled YOLO11s

Question: can a cheap inference-time change lift recall on panels under 16 px, where every YOLO11s setting is below 0.2?

The packaged YOLO11s (the 320 px run trained from COCO weights, seed 0) sees a 256 px tile at 320 px. Here the tile is cut into crops that the model sees at 320 px each, so a panel is enlarged 2 to 2.5 times instead of 1.25 times; the boxes are mapped back to tile pixels and merged with non-maximum suppression (NMS) over the whole tile. Nothing is retrained. Four arms, each scored on the same benchmark:

| Arm | What runs per chip |
|---|---|
| plain | the tile at 320 px (what the package does) |
| tiled | four 128 px crops (at 0 and 128), each scaled to 320 px, boxes merged: the task as specified |
| tiled + plain pass | the four crops plus the plain pass, merged, so large panels still come from the whole tile |
| 160 px crops (overlap) + plain pass | four 160 px crops with 64 px overlap (scaled 2 times) plus the plain pass, merged |

Scoring follows `EVALUATION_PROTOCOL.md` for each arm separately: every image is scored and the counts are checked against `manifest.json`; the confidence is chosen on validation at native zoom (the score scale differs between arms) and applied unchanged to test and to every degraded zoom; validation is scored at every zoom like test and the test split is read once per arm.

## What is here
| Path | Content |
|---|---|
| `scripts/evaluate_tiled.py` | Scores all arms on validation and test at zoom 21 to 18, measures CPU latency, prints the tables with `--summarize` |
| `scripts/evaluate_yolo.py` | Shared reading and checking of the dataset splits |
| `reports/eval_tiled_inference.json` | The report: per arm the chosen confidence, `val` and `test` blocks per zoom, recall by size, false boxes per km2, and the latency |
| `weights/yolo11s_coco_seed0_320_best.pt` | The checkpoint scored (the packaged model's training run) |
| `tests/` | Plumbing tests (crop geometry, box mapping, merging, clear messages without data) |

## Results on the Freetown test split, zoom 21 (960 tiles, 657 boxes, 86 of them under 16 px)
| Arm | conf | AP50 | P | R | F1 | R under 16 px | R 16-32 px | R over 32 px | false boxes per km2 |
|---|---|---|---|---|---|---|---|---|---|
| plain | 0.5 | 0.864 | 0.83 | 0.67 | 0.744 | 0.05 (4 of 86) | 0.62 | 0.82 | 9.7 |
| tiled | 0.4 | 0.499 | 0.48 | 0.52 | 0.499 | 0.09 (8 of 86) | 0.56 | 0.60 | 29.1 |
| tiled + plain pass | 0.5 | 0.765 | 0.69 | 0.70 | 0.696 | 0.06 (5 of 86) | 0.66 | 0.85 | 9.7 |
| 160 px crops (overlap) + plain pass | 0.5 | 0.746 | 0.64 | 0.72 | 0.680 | 0.08 (7 of 86) | 0.68 | 0.87 | 14.6 |

Validation, zoom 21:

| Arm | conf | AP50 | P | R | F1 | R under 16 px | false boxes per km2 |
|---|---|---|---|---|---|---|---|
| plain | 0.5 | 0.765 | 0.70 | 0.65 | 0.672 | 0.11 (4 of 37) | 7.1 |
| tiled | 0.4 | 0.572 | 0.42 | 0.52 | 0.462 | 0.19 (7 of 37) | 17.6 |
| tiled + plain pass | 0.5 | 0.729 | 0.58 | 0.66 | 0.620 | 0.16 (6 of 37) | 10.6 |
| 160 px crops (overlap) + plain pass | 0.5 | 0.727 | 0.65 | 0.70 | 0.675 | 0.19 (7 of 37) | 7.1 |

AP50 on the test split by zoom:

| Arm | z21 | z20 | z19 | z18 |
|---|---|---|---|---|
| plain | 0.864 | 0.842 | 0.697 | 0.422 |
| tiled | 0.499 | 0.439 | 0.244 | 0.038 |
| tiled + plain pass | 0.765 | 0.733 | 0.596 | 0.369 |
| 160 px crops (overlap) + plain pass | 0.746 | 0.712 | 0.589 | 0.356 |

CPU time per chip (PyTorch, one chip at a time, 100 chips: 75 with panels and 25 empty, not the test mix of about 40% panel tiles; reading, cropping, prediction and merging included; arms alternate their order per chip). The report holds the run below, taken while the laptop CPU was shared with another job; an earlier run of the same measurement on an idle machine gave 82, 202, 277 and 278 ms (2.5, 3.4 and 3.4 times plain), so the absolute values depend on the machine load and the ratios are what carries over.

| Arm | median ms | 95th percentile ms | times plain |
|---|---|---|---|
| plain | 197.4 | 259.3 | 1.0 |
| tiled | 517.0 | 583.2 | 2.6 |
| tiled + plain pass | 720.7 | 840.6 | 3.6 |
| 160 px crops (overlap) + plain pass | 715.5 | 820.3 | 3.6 |

## Findings
* **Small panels:** every tiled arm finds more panels under 16 px: 1 to 4 boxes of 86 on test (4 hits plain; 5, 7 and 8 tiled) and 2 to 3 boxes of 37 on validation (4 plain; 6 to 7 tiled). Recall for this size stays below 0.2 on both splits for every arm. The gain rests on a handful of boxes.
* **AP50:** no tiled arm beats the plain run at any zoom on either split. At zoom 21 on test the loss is 0.36 for the tiled arm, 0.10 with the plain pass added and 0.12 for the overlapping variant; on validation 0.19, 0.04 and 0.04.
* **F1, large panels and false boxes:** on test the tiled arm loses 0.24 F1 and recall on panels over 32 px falls from 0.82 to 0.60, because a panel cut by a crop border yields two partial boxes that NMS cannot join; it also has 6 false boxes on the 577 empty test tiles against 2 for the plain run (29.1 and 9.7 per km2). With the plain pass the large panels come back (0.85) and the false boxes equal the plain run (2), but F1 is still 0.05 lower; the overlapping variant is 0.06 lower in F1 with 3 false boxes (14.6 per km2). On validation the overlapping variant is level with the plain run in F1 (0.675 against 0.672) and in false boxes (7.1 per km2), so its loss there is AP50 only.
* **Coarser zoom:** the tiled arms are below the plain run on test at every zoom; at zoom 18 the tiled arm reaches AP50 0.04 against 0.42, because the crops remove the context the model needs.
* **Cost:** 2.5 to 2.6 times the CPU time per chip for the tiled arm and 3.4 to 3.6 times with the plain pass, over two measurement runs; probably below four times because the four crops are predicted as one batch.

## Decision
Drop it. The small-panel gain is 1 to 4 boxes of 86 and never lifts recall for that size to 0.2, no tiled arm improves AP50 at any zoom on either split, keeping the large panels needs the plain pass and then still costs 0.10 to 0.12 AP50 and 0.05 to 0.06 F1 on test, and the CPU time per chip grows 2.5 to 3.6 times. Tiled, upsampled inference is not adopted as an optional inference setting. In the input-size study a larger training input raised small-panel recall (validation 0.09 at 320 px, 0.15 at 416 px, 0.19 at 640 px) but cost F1 and zoom-18 AP50 and was not adopted; more labels of small panels have not been tested.

## Run
```bash
pip install -r requirements.txt                       # after torch and torchvision for your GPU
python -m pytest tests -q
python scripts/evaluate_tiled.py                      # needs data/yolo_freetown (images, labels, manifest.json); about 10 minutes on a GPU, hours on a CPU
python scripts/evaluate_tiled.py --summarize          # prints the tables above from reports/eval_tiled_inference.json
```
The Freetown dataset is built by the conversion scripts of the other task folders. `--latency-chips 0` skips the latency measurement. An existing report is only overwritten with `--force`.
