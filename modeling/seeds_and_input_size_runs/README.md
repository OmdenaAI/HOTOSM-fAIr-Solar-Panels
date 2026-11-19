# Solar Panels: Seeds and input-size runs for the final base model

Question: how much does the YOLO11s base model move from seed to seed, and does a larger training input help small panels enough to change the v1 choice?

All runs: YOLO11s from COCO weights, full Freetown train split, 40 epochs, patience 10, batch 16 (8 at 640 px), flips 0.5/0.5, mosaic 1.0 (off for the last 10 epochs), scale 0.5. Only the seed and the training/inference size change. Scoring follows `EVALUATION_PROTOCOL.md`: confidence chosen on validation, test split (960 tiles) scored once, zoom 21 down to 18.

## What is here
| Path | Content |
|---|---|
| `scripts/run_trials.py` | Runs the trials in stages and writes `reports/seed_summary.json` with `--summarize` |
| `scripts/train_yolo.py`, `scripts/evaluate_yolo.py` | Training and scoring, same recipe and protocol as the earlier trials |
| `scripts/stage_box_dataset.py` | Brings the Freetown YOLO dataset into this folder |
| `configs/` | Training recipe |
| `solar_modeling/` | Metrics, splits, geo helpers |
| `reports/eval_yolo11s_s<seed>_<size>.json` | Test report per run |
| `reports/reference/` | Seed 0 at 320 px (the base-model run), for comparison |
| `reports/seed_summary.json` | Every run in one file |
| `runs/<run>/` | `args.yaml`, per-epoch `results.csv`, training curves and confusion matrices |
| `weights/yolo11s_coco_seed0_320_best.pt` | Seed 0 at 320 px, the v1 candidate checkpoint |
| `input_size_slides/` | Short deck on the input-size trials, its figures and the build script |
| `EVALUATION_PROTOCOL.md` | Scoring rules |

## Results (Freetown test, mean over seeds, range in brackets)
| Input | Runs | AP50 | F1 | AP50 z18 | Recall <16 px |
|---|---|---|---|---|---|
| 256 px | 1 | 0.834 | 0.679 | 0.377 | 0.01 |
| 320 px | 3 | 0.848 (0.832 to 0.864) | 0.735 (0.715 to 0.745) | 0.386 | 0.03 |
| 416 px | 3 | 0.839 (0.805 to 0.865) | 0.727 (0.677 to 0.756) | 0.364 | 0.07 |
| 640 px (batch 8) | 1 | 0.823 | 0.757 | 0.256 | 0.14 |

Per run:

| Input | Seed | AP50 | P | R | F1 | Recall <16 px | AP50 z19 | AP50 z18 |
|---|---|---|---|---|---|---|---|---|
| 320 px | 0 | 0.864 | 0.830 | 0.674 | 0.744 | 0.05 | 0.697 | 0.422 |
| 320 px | 1 | 0.832 | 0.818 | 0.683 | 0.745 | 0.02 | 0.669 | 0.363 |
| 320 px | 2 | 0.847 | 0.782 | 0.659 | 0.715 | 0.03 | 0.697 | 0.373 |
| 416 px | 0 | 0.848 | 0.785 | 0.729 | 0.756 | 0.12 | 0.676 | 0.390 |
| 416 px | 1 | 0.865 | 0.840 | 0.677 | 0.750 | 0.07 | 0.664 | 0.384 |
| 416 px | 2 | 0.805 | 0.766 | 0.606 | 0.677 | 0.02 | 0.652 | 0.319 |
| 256 px | 0 | 0.834 | 0.845 | 0.568 | 0.679 | 0.01 | 0.679 | 0.377 |
| 640 px | 0 | 0.823 | 0.751 | 0.763 | 0.757 | 0.14 | 0.675 | 0.256 |

## Findings
* Seed spread at 320 px is about 0.03 in AP50 and 0.03 in F1. Any difference smaller than that between two runs is a tie.
* 416 px is a tie with 320 px on AP50 and F1, with a wider seed spread, a small gain on panels under 16 px (0.07 against 0.03 recall) and a lower AP50 at zoom 18.
* 640 px gives the best small-panel recall (0.14) but the worst zoom-18 AP50 (0.256), needs batch 8 to fit a 6 GB GPU and takes about three times longer to train.
* 256 px is below 320 px on F1 (0.679) and on small panels.

## Decision
Keep 320 px for v1. The packaged seed 0 checkpoint is the best of the three seeds, so documents quote the three-seed mean and range (AP50 0.848, 0.832 to 0.864; F1 0.735, 0.715 to 0.745) next to the seed 0 numbers (AP50 0.864, F1 0.744). The package keeps its 320 px input, preprocessing and STAC values.

## Run
```bash
pip install -r requirements.txt
python scripts/stage_box_dataset.py --from <path to the Freetown YOLO dataset>
python scripts/run_trials.py --dry-run
python scripts/run_trials.py             # seeds 1 and 2 at 320 px, seed 0 at 416 px
python scripts/run_trials.py --stage2    # seeds 1 and 2 at 416 px
python scripts/run_trials.py --stage3    # 256 px and 640 px, seed 0
python scripts/run_trials.py --summarize
```
Run one job at a time; two jobs on the same GPU made epochs about ten times slower.
