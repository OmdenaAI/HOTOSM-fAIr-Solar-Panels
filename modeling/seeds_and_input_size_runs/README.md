# Solar Panels: Seeds and input-size runs for the final base model

Question: how much does the YOLO11s base model move from seed to seed, and does a larger training input help small panels enough to change the v1 choice?

All runs: YOLO11s from COCO weights, full Freetown train split, 40 epochs, patience 10, batch 16 (8 at 640 px), flips 0.5/0.5, mosaic 1.0 (off for the last 10 epochs), scale 0.5. Only the seed and the training/inference size change. Scoring follows `EVALUATION_PROTOCOL.md`: the confidence is chosen on the validation split (935 tiles), validation and test are scored at zoom 21 down to 18, and every report records the input size it was scored at. The input size is chosen on the validation scores; the test split (960 tiles) is scored once per run and reported after the choice.

## What is here
| Path | Content |
|---|---|
| `scripts/run_trials.py` | Runs the trials in stages; `--summarize` prints the validation and test tables and writes `reports/seed_summary.json` |
| `scripts/train_yolo.py`, `scripts/evaluate_yolo.py` | Training and scoring, same recipe and protocol as the earlier trials |
| `scripts/stage_box_dataset.py` | Brings the Freetown YOLO dataset into this folder (built in a temporary folder, checked against the manifest, then moved into place) |
| `configs/` | Training recipe |
| `solar_modeling/` | Metrics, splits, geo helpers |
| `reports/eval_yolo11s_s<seed>_<size>.json` | Report per run: `val` and `test` blocks per zoom, chosen confidence, input size, tile and box counts |
| `reports/reference/` | Seed 0 at 320 px (the base-model run), for comparison |
| `reports/seed_summary.json` | Every run in one file |
| `runs/<run>/` | `args.yaml`, per-epoch `results.csv`, training curves and confusion matrices |
| `weights/yolo11s_coco_seed0_320_best.pt` | Seed 0 at 320 px, the v1 candidate checkpoint |
| `input_size_slides/` | Short deck on the input-size trials, its figures and the build script |
| `EVALUATION_PROTOCOL.md` | Scoring rules |

## Selection on validation (native zoom unless marked)
| Input | Run | conf | AP50 | P | R | F1 | Recall <16 px | AP50 z18 |
|---|---|---|---|---|---|---|---|---|
| 256 px | seed 0 | 0.6 | 0.783 | 0.61 | 0.55 | 0.581 | 0.00 | 0.195 |
| 320 px | seed 0 | 0.5 | 0.765 | 0.70 | 0.65 | 0.672 | 0.11 | 0.265 |
| 320 px | seed 1 | 0.5 | 0.773 | 0.71 | 0.67 | 0.686 | 0.08 | 0.251 |
| 320 px | seed 2 | 0.5 | 0.770 | 0.69 | 0.65 | 0.669 | 0.08 | 0.267 |
| 416 px | seed 0 | 0.4 | 0.756 | 0.52 | 0.68 | 0.589 | 0.19 | 0.261 |
| 416 px | seed 1 | 0.5 | 0.756 | 0.56 | 0.64 | 0.599 | 0.14 | 0.281 |
| 416 px | seed 2 | 0.5 | 0.768 | 0.63 | 0.66 | 0.645 | 0.14 | 0.284 |
| 640 px (batch 8) | seed 0 | 0.3 | 0.752 | 0.52 | 0.73 | 0.607 | 0.19 | 0.238 |

Mean over seeds, range in brackets:

| Input | Runs | AP50 | F1 | Recall <16 px | AP50 z18 |
|---|---|---|---|---|---|
| 256 px | 1 | 0.783 | 0.581 | 0.00 | 0.195 |
| 320 px | 3 | 0.769 (0.765 to 0.773) | 0.676 (0.669 to 0.686) | 0.09 | 0.261 (0.251 to 0.267) |
| 416 px | 3 | 0.760 (0.756 to 0.768) | 0.611 (0.589 to 0.645) | 0.15 | 0.275 (0.261 to 0.284) |
| 640 px (batch 8) | 1 | 0.752 | 0.607 | 0.19 | 0.238 |

What validation says:
* 320 px has the best F1 at every seed (0.669 to 0.686) and the best AP50 after 256 px; its three seeds sit within 0.02 of each other.
* 416 px loses 0.06 F1 on average (0.611) because precision drops (0.52 to 0.63 against about 0.70), gains on panels under 16 px (0.15 against 0.09 recall) and is level on zoom 18 (0.275 against 0.261, inside the seed spread).
* 640 px has the best small-panel recall (0.19) but the lowest precision and the lowest zoom-18 AP50 of the sizes above 256 px, needs batch 8 to fit a 6 GB GPU and takes about three times longer to train.
* 256 px has the highest AP50 at native zoom (0.783) but the lowest F1 (0.581), no small-panel recall and the weakest zoom 18 (0.195).

## Decision
Keep 320 px for v1, chosen on validation: best F1 at every seed, tight seed range, level with 416 px on zoom 18, and a 320 px ONNX input stays small. The packaged checkpoint is seed 0; documents quote the three-seed mean and range next to the seed 0 numbers. The package keeps its 320 px input, preprocessing and STAC values.

## Test (scored once per run, after the choice)
Mean over seeds, range in brackets:

| Input | Runs | AP50 | F1 | AP50 z18 | Recall <16 px |
|---|---|---|---|---|---|
| 256 px | 1 | 0.834 | 0.679 | 0.377 | 0.01 |
| 320 px | 3 | 0.848 (0.832 to 0.864) | 0.735 (0.715 to 0.745) | 0.386 | 0.03 |
| 416 px | 3 | 0.839 (0.805 to 0.865) | 0.727 (0.677 to 0.756) | 0.364 | 0.07 |
| 640 px (batch 8) | 1 | 0.823 | 0.757 | 0.256 | 0.14 |

Per run:

| Input | Seed | AP50 | P | R | F1 | Recall <16 px | FP per km2 | AP50 z19 | AP50 z18 |
|---|---|---|---|---|---|---|---|---|---|
| 320 px | 0 | 0.864 | 0.83 | 0.67 | 0.744 | 0.05 | 10 | 0.697 | 0.422 |
| 320 px | 1 | 0.832 | 0.82 | 0.68 | 0.745 | 0.02 | 10 | 0.669 | 0.363 |
| 320 px | 2 | 0.847 | 0.78 | 0.66 | 0.715 | 0.03 | 15 | 0.697 | 0.373 |
| 416 px | 0 | 0.848 | 0.78 | 0.73 | 0.756 | 0.12 | 15 | 0.676 | 0.390 |
| 416 px | 1 | 0.865 | 0.84 | 0.68 | 0.750 | 0.07 | 10 | 0.664 | 0.384 |
| 416 px | 2 | 0.805 | 0.77 | 0.61 | 0.677 | 0.02 | 15 | 0.652 | 0.319 |
| 256 px | 0 | 0.834 | 0.84 | 0.57 | 0.679 | 0.01 | 5 | 0.679 | 0.377 |
| 640 px | 0 | 0.823 | 0.75 | 0.76 | 0.757 | 0.14 | 15 | 0.675 | 0.256 |

What the test scores add:
* The seed spread of the chosen size is about 0.03 in AP50 (0.832 to 0.864) and 0.03 in F1 (0.715 to 0.745). Any difference smaller than that between two runs is a tie.
* 320 px and 416 px are a tie on test AP50 and F1; 416 px has the wider seed spread (AP50 0.805 to 0.865) and the lower zoom-18 AP50, as on validation.
* 640 px and 256 px repeat their validation pattern: 640 px finds the most small panels and collapses at zoom 18 (0.256); 256 px has the lowest F1.
* Test scores are higher than validation scores for every run (for example F1 0.735 against 0.676 at 320 px): the validation split has fewer positive tiles (141 against 383) and a larger share of sampled empty tiles, so its precision at the chosen confidence is lower. The ranking of the sizes is the same on both splits.

## Run
```bash
pip install -r requirements.txt
python scripts/stage_box_dataset.py --from <path to the Freetown YOLO dataset>   # --replace to stage a fresh copy over an old one
python scripts/run_trials.py --dry-run
python scripts/run_trials.py             # seeds 1 and 2 at 320 px, seed 0 at 416 px
python scripts/run_trials.py --stage2    # seeds 1 and 2 at 416 px
python scripts/run_trials.py --stage3    # 256 px and 640 px, seed 0
python scripts/run_trials.py --summarize
```
`evaluate_yolo.py` scores every image of a split, stops if an image has no label file (pass `--missing-labels negative` to score such images as empty tiles) or if the tile and box counts differ from `manifest.json`, and takes the input size from the checkpoint unless `--imgsz` is given. Run one job at a time; two jobs on the same GPU made epochs about ten times slower.
