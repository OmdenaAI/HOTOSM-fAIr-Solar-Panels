# Trial D: pretraining on other datasets, then Freetown

Question: does pretraining YOLO11s on similar non-Freetown solar datasets and then fine-tuning on Freetown beat starting from COCO weights, and at which amount of Freetown data?

Pretrain set A: Kakuma (panels merged at 0.5 m), PV01 and Queens, 1,572 train and 349 validation images with a spatial hold-out. PV01 is 88% of the training boxes. Every score below is the Freetown test split (960 tiles, zoom 21), confidence chosen on validation, 320 px, following `finetune_recipes/EVALUATION_PROTOCOL.md`.

## What is here
| Path | Content |
|---|---|
| `first_pass/scripts/build_pretrain_set.py` | Builds pretrain set A |
| `first_pass/scripts/make_freetown_subsets.py` | Nested 10% and 25% subsets of the Freetown train tiles |
| `first_pass/scripts/run_combination_v2.py` | Pretrain, score zero-shot on Freetown, fine-tune on 10%, 25% and 100% with COCO controls; `--summarize` |
| `first_pass/results/` | `eval_v2_*.json`, `pretrainA_manifest.json`, `pretrainA_dataset.yaml`, `runs/*/results.csv` and `args.yaml` |
| `finetune_recipes/scripts/run_trials.py` | The follow-up: five fine-tuning recipes on 10% and 25% of Freetown, seeds 0 to 2 where run; `--summarize` |
| `finetune_recipes/reports/` | Test report per run, `summary.json`, and `reference/` with the first-pass reports |
| `finetune_recipes/runs/` | `args.yaml`, per-epoch `results.csv` and curves per run (`gradual_*_p1/p2/p3` are the three phases) |
| `finetune_recipes/weights/pretrainA_best.pt` | The pretrained checkpoint both parts start from |
| `finetune_recipes/configs/` | Training recipe |

## 1. First pass: all layers fine-tuned at the base recipe (AdamW lr 2e-3, seed 0)
| Run | AP50 | P | R | F1 | AP50 z19 | AP50 z18 |
|---|---|---|---|---|---|---|
| pretrain A, no Freetown training (zero-shot) | 0.686 | 0.48 | 0.54 | 0.510 | 0.322 | 0.088 |
| COCO to Freetown 10% | 0.676 | 0.52 | 0.60 | 0.560 | 0.411 | 0.274 |
| pretrain A to Freetown 10% | 0.744 | 0.42 | 0.56 | 0.480 | 0.530 | 0.253 |
| COCO to Freetown 25% | 0.797 | 0.68 | 0.72 | 0.701 | 0.625 | 0.374 |
| pretrain A to Freetown 25% | 0.750 | 0.71 | 0.51 | 0.592 | 0.478 | 0.106 |
| COCO to Freetown 100% | 0.864 | 0.83 | 0.67 | 0.744 | 0.697 | 0.422 |
| pretrain A to Freetown 100% | 0.830 | 0.74 | 0.71 | 0.724 | 0.658 | 0.332 |

The 10% and 25% fine-tunes stopped at epoch 11 with the best epoch at 1: the pretrained weights were already near their best and further training on the small subsets overfit.

## 2. Follow-up: how the pretrained weights are fine-tuned (AdamW set explicitly, cosine schedule)
Gradual unfreezing: head only at lr 1e-3 for 8 epochs, then neck and head at 5e-4 for 10, then everything at 2e-4 for 12.

10% of the Freetown train tiles:

| Recipe | Seeds | AP50 | F1 |
|---|---|---|---|
| COCO weights, all layers, lr 2e-3 (first-pass recipe) | 0 (first pass) | 0.676 | 0.560 |
| COCO weights, all layers, lr 1e-3 | 0 | 0.797 | 0.547 |
| pretrain A weights, all layers, lr 1e-3 | 0 | 0.747 | 0.607 |
| pretrain A weights, backbone frozen, lr 1e-3 | 0 | 0.751 | 0.602 |
| pretrain A weights, gradual unfreezing (head, then neck and head, then all) | 0 | 0.809 | 0.697 |

25% of the Freetown train tiles:

| Recipe | Seeds | AP50 | F1 |
|---|---|---|---|
| COCO weights, all layers, lr 2e-3 (first-pass recipe) | 0 (first pass), 1, 2 | 0.804 (0.796 to 0.820) | 0.695 (0.657 to 0.727) |
| COCO weights, all layers, lr 1e-3 | 0, 1, 2 | 0.804 (0.789 to 0.819) | 0.644 (0.626 to 0.656) |
| pretrain A weights, all layers, lr 1e-3 | 0 | 0.784 | 0.573 |
| pretrain A weights, backbone frozen, lr 1e-3 | 0 | 0.785 | 0.686 |
| pretrain A weights, gradual unfreezing (head, then neck and head, then all) | 0, 1, 2 | 0.815 (0.808 to 0.824) | 0.698 (0.689 to 0.709) |

## Conclusion
* Fine-tuning every layer at the base learning rate throws away what the pretraining learned: at 25% and 100% of Freetown it scores below the COCO start.
* Gradual unfreezing fixes that. At 10% of Freetown it gives AP50 0.809 and F1 0.697 against 0.676 and 0.560 from COCO (one seed); at 25% it ties with COCO (0.815 against 0.804 AP50 over three seeds, inside the 0.03 seed spread).
* With the full Freetown train split, pretraining brings no gain (0.830 against 0.864 in the first pass).
* Not adopted for v1: the release model is Freetown-only from COCO. Pretrain A with gradual unfreezing is the recipe for a new area with only a few hundred labelled tiles.

## Run
```bash
cd first_pass && pip install -r requirements.txt
python scripts/build_pretrain_set.py --out data/yolo_pretrain_A     # needs the raw Kakuma, PV01 and Queens data
python scripts/make_freetown_subsets.py                             # needs data/yolo_freetown
python scripts/run_combination_v2.py --dry-run
python scripts/run_combination_v2.py --summarize
cd ../finetune_recipes
python scripts/run_trials.py --dry-run
python scripts/run_trials.py --size f25
python scripts/run_trials.py --size f10 --arms coco_lr1e-3 gradual
python scripts/run_trials.py --summarize
```
