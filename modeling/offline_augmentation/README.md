# Solar Panels: Offline augmentation trials (rotated copies and shrink mosaics)

Question: does adding offline augmented tiles to the TRAIN split (val and test untouched) help, beyond the on-the-fly augmentation the trainer already does?
Raw data is never modified; extra tiles live in `data/aug_B1` and `data/aug_B2`. Split is HOT's own (8,657 / 935 / 960), not re-split.

Arms (equal image-views: 32 epochs on about 10.8k tiles vs 40 epochs on 8,657):
- **B1** every positive train tile once, rotated 90 or 270 degrees (180 equals the two flips already applied).
- **B2** 1,500 2x2 and 600 3x3 mosaics of shrunk train tiles (mimics zoom 20 and about 19.6), boxes under 3 px dropped.

## YOLO11s, 3 seeds each, mean (min to max), test, zoom 21 unless noted
| Arm | AP50 | F1 | P | R | Recall <16 px | FP/km2 | z19 AP50 |
|---|---|---|---|---|---|---|---|
| A0 raw | 0.848 | 0.735 | 0.810 | 0.672 | 0.035 | 11.3 | 0.688 |
| B1 rot90 | 0.845 | 0.731 | 0.828 | 0.656 | 0.035 | 8.1 | 0.688 |
| B2 shrink | 0.846 | 0.724 | 0.749 | 0.703 | 0.078 | 21.0 | 0.711 |

Full table with ranges: `reports/summary.md`; per-run reports in `reports/eval_*.json`. Seed noise is about 0.03, so AP50 and F1 differences are ties.

## EfficientNet-B3 Faster R-CNN, B2 data, 1 seed (screen only)
| Run | AP50 | F1 | Recall <16 px | FP/km2 | z20 | z19 |
|---|---|---|---|---|---|---|
| EfficientNet-B3 challenger (raw, seed 0) | 0.887 | 0.762 | 0.49 | 39 | 0.849 | 0.702 |
| E1 (raw + B2, 16 epochs) | 0.892 | 0.737 | 0.52 | 48.5 | 0.865 | 0.669 |

## Conclusion
- Success criteria (recall <16 px above 0.15, AP50 within 0.03, FP/km2 not much higher) were met by no arm.
- B1 changes nothing. B2 doubles small-box recall (0.035 to 0.078) and lifts z19, but costs precision and about 10 FP/km2.
- E1 is within noise on AP50, lower on F1, higher on FP. The packaged EfficientNet-B3 weights are not replaced.

## What is here
| Path | Content |
|---|---|
| `scripts/build_aug.py` | Writes the extra train tiles of each arm (`--arm rot90`, `--arm shrink`) and the dataset yaml files; never reads val or test |
| `scripts/check_aug.py` | Draws boxes on a few augmented tiles (`reports/aug_check.png`) |
| `scripts/run_trials.py` | Runs the six YOLO11s arms (B2 then B1, seeds 0 to 2) with the epoch count matched to the baseline's image count; `--summarize` |
| `scripts/effnet_detector.py`, `effnet_rescore.py` | The EfficientNet-B3 Faster R-CNN run on raw + B2 (E1) and its wide-grid rescoring |
| `scripts/train_yolo.py`, `evaluate_yolo.py` | Training and scoring, same recipe and protocol as the other trials |
| `data/dataset_*.yaml` | Dataset definitions of the three arms (train lists the raw tiles plus the arm's extra tiles) |
| `reports/` | Test report per run, `baseline_A0/` (the three raw-data seeds), `summary.json` and `.md`, `aug_check.png` |
| `runs/<run>/` | `args.yaml`, per-epoch `results.csv`, curves |
| `EVALUATION_PROTOCOL.md` | Scoring rules |

Not copied: the augmented tiles themselves (278 MB and 303 MB, rebuilt by `build_aug.py`), the raw dataset and the checkpoints.

## Run
```bash
pip install -r requirements.txt
python scripts/build_aug.py --arm rot90  --out data/aug_B1 --seed 0     # needs data/yolo_freetown
python scripts/build_aug.py --arm shrink --out data/aug_B2 --seed 0
python scripts/build_aug.py --write-yaml
python scripts/run_trials.py --dry-run
python scripts/run_trials.py && python scripts/run_trials.py --summarize
python scripts/effnet_detector.py --backbone b3 --epochs 16 --name effnet_b3_E1_B2     # E1, raw + B2
```
