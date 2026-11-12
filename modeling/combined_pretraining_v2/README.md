# Solar Panels: Combined-dataset pretraining (v2) and sample-efficiency test

Status: done

## What is here
| Path | Content |
|---|---|
| `scripts/build_pretrain_set.py` | Builds pretrain set A from Kakuma (merged at 0.5 m), PV01 and Queens |
| `scripts/make_freetown_subsets.py` | 10% and 25% Freetown subsets |
| `scripts/run_combination_v2.py` | Runs and summarises the whole experiment (`--summarize`) |
| `results/` | `eval_v2_*.json`, `pretrainA_manifest.json`, `combination_v2.log`, `runs/*/results.csv` and `args.yaml` |
| `weights/` | `pretrainA_best.pt` and `pretrainA_ft_freetown100_best.pt` |

## Results (Freetown test, one seed)
| Run | AP50 z21 | P | R | F1 | AP50 z19 | AP50 z18 |
|---|---|---|---|---|---|---|
| pretrainA, no Freetown (zero-shot) | 0.686 | 0.48 | 0.54 | 0.510 | 0.322 | 0.088 |
| COCO to Freetown 10% | 0.676 | 0.52 | 0.60 | 0.560 | 0.411 | 0.274 |
| pretrainA to Freetown 10% | 0.744 | 0.42 | 0.56 | 0.480 | 0.530 | 0.253 |
| COCO to Freetown 25% | 0.797 | 0.68 | 0.72 | 0.701 | 0.625 | 0.374 |
| pretrainA to Freetown 25% | 0.750 | 0.71 | 0.51 | 0.592 | 0.478 | 0.106 |
| COCO to Freetown 100% | 0.864 | 0.83 | 0.67 | 0.744 | 0.697 | 0.422 |
| pretrainA to Freetown 100% | 0.830 | 0.74 | 0.71 | 0.724 | 0.658 | 0.332 |

Conclusion: pretraining helps AP50 only at 10% Freetown and hurts at 25% and 100%. Recommendation: release Freetown-only first, combination later.

## Run
```bash
pip install -r requirements.txt
python scripts/build_pretrain_set.py --out data/yolo_pretrain_A     # needs data/raw/kakuma, PV01_full and the Queens output
python scripts/make_freetown_subsets.py                             # needs data/yolo_freetown, the converted Freetown dataset
python scripts/run_combination_v2.py --dry-run
python scripts/run_combination_v2.py --summarize
```

## Acceptance check
Scripts, summary table and recommendation committed: yes.

## Open points
* PV01 is 88% of the training boxes; the effect is untested.
* The 10% and 25% fine-tunes stopped at epoch 11 with the best at epoch 1; a lower learning rate was not tried.
