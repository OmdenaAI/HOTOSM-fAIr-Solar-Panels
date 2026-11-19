# Few-tile adaptation check: gradual unfreezing on a new area

Question: when a mapper has only a few hundred labelled tiles, does starting from the pretrained weights (pretrain set A, fine-tuned with gradual unfreezing) beat starting from COCO weights?

Two checks, both with YOLO11s at 320 px, AdamW, cosine schedule, the augmentation of `configs/yolo11s_baseline.yaml`, and scoring under `EVALUATION_PROTOCOL.md` (confidence chosen on validation, validation columns used for conclusions, test scored once):

1. The 10% Freetown arm repeated with seeds 1 and 2, to state the range.
2. A new area, Kakuma and Kalobeyei (panels merged at 0.5 m into group boxes, the same object unit as Freetown), with a few hundred tiles: COCO start against pretrained start with gradual unfreezing on the same tiles.

Pretrain set A is described in the trial D folder (`trial_d_pretrain_then_freetown`): Kakuma, PV01 and Queens, no Freetown. Gradual unfreezing: head only at lr 1e-3 for 8 epochs, then neck and head at 5e-4 for 10, then all layers at 2e-4 for 12.

## What is here
| Path | Content |
|---|---|
| `scripts/run_trials.py` | Freetown arms (`--size f10 --arms coco_lr1e-3 gradual --seeds 1 2`); `--summarize` prints the table |
| `scripts/build_kakuma_adaptation_sets.py` | Builds three Kakuma train, validation and test splits from the tiles that pretrain set A held out |
| `scripts/run_kakuma_trials.py` | Zero-shot, COCO start and gradual unfreezing on each split; `--summarize` prints the tables and the paired differences |
| `scripts/evaluate_kakuma.py`, `evaluate_yolo.py` | Scoring of a Kakuma split and of the Freetown benchmark |
| `scripts/train_yolo.py`, `stage_data.py` | Training and Freetown staging |
| `reports/eval_*_f10_s*.json` | Freetown 10% reports, seeds 0 to 2, with `val` and `test` blocks per zoom |
| `reports/eval_kakuma_*.json`, `kakuma_summary.json` | Kakuma reports per start and split (validation and test) and the summary |
| `runs/` | `args.yaml`, per-epoch `results.csv` and curves of every run (`*_p1/p2/p3` are the three gradual phases) |
| `weights/pretrainA_best.pt` | Pretrained checkpoint both checks start from |
| `tests/` | Plumbing tests for the Kakuma split builder and the manifest check |

## 1. 10% of Freetown, three seeds
| Start | Seed | val AP50 | val F1 | test AP50 | test F1 |
|---|---|---|---|---|---|
| COCO, all layers, lr 1e-3 | 0 | 0.744 | 0.567 | 0.797 | 0.547 |
| | 1 | 0.718 | 0.543 | 0.799 | 0.666 |
| | 2 | 0.718 | 0.567 | 0.803 | 0.670 |
| | mean (range) | 0.727 (0.718 to 0.744) | 0.559 (0.543 to 0.567) | 0.800 (0.797 to 0.803) | 0.628 |
| Pretrain A, gradual unfreezing | 0 | 0.714 | 0.572 | 0.809 | 0.697 |
| | 1 | 0.714 | 0.634 | 0.812 | 0.689 |
| | 2 | 0.706 | 0.541 | 0.816 | 0.669 |
| | mean (range) | 0.711 (0.706 to 0.714) | 0.582 (0.541 to 0.634) | 0.812 (0.809 to 0.816) | 0.685 |

* Gradual unfreezing reaches validation AP50 0.706 to 0.714 over three seeds and test AP50 0.809 to 0.816; the COCO start reaches 0.718 to 0.744 and 0.797 to 0.803.
* The differences in mean AP50 are about 0.015 lower on validation and 0.013 higher on test, both under the 0.03 level that counts as noise. Validation F1 differs by 0.023 in favour of gradual unfreezing with a seed range (0.541 to 0.634) that covers the COCO runs.
* The first seed-0 result (test AP50 0.809, F1 0.697 against 0.797 and 0.547) does not turn into a gain with more seeds.

## 2. New area: Kakuma and Kalobeyei
The tiles are the whole Kakuma and Kalobeyei source tiles that pretrain A kept out of its training split (269 tiles of 256 px, 11 source tiles). `build_kakuma_adaptation_sets.py` writes three splits; in each, whole source tiles go to train, validation or test (chips of one source tile are never on both sides, but neighbouring source tiles can be), and the test tiles differ between splits.

| Split | Train tiles (with panels, boxes) | Validation tiles | Test tiles (with panels, boxes) | Test source tiles |
|---|---|---|---|---|
| s0 | 158 (112, 122) | 45 | 66 (35, 40) | kakuma_15_tile_25, kalobeyei_03_tile_10, kalobeyei_03_tile_11 |
| s1 | 152 (83, 96) | 64 | 53 (34, 35) | kakuma_17_tile_5, kalobeyei_03_tile_7, kalobeyei_03_tile_8 |
| s2 | 166 (111, 125) | 33 | 70 (36, 39) | kakuma_17_tile_11, kalobeyei_01_tile_5, kalobeyei_03_tile_6 |

Each start is trained on the training tiles of a split (training seed = split number, so seed spread and split spread are not separated) and scored on that split's validation and test tiles. The pretrained weights are also scored as they are, with no training on the split.

| Start | val AP50 | val F1 | test AP50 | test F1 |
|---|---|---|---|---|
| Pretrain A, no training on the split | 0.903 (0.851 to 0.968) | 0.908 (0.857 to 0.933) | 0.910 (0.910 to 0.911) | 0.883 (0.849 to 0.905) |
| COCO start, all layers, lr 1e-3 | 0.608 (0.325 to 0.919) | 0.608 (0.444 to 0.833) | 0.585 (0.288 to 0.866) | 0.588 (0.419 to 0.722) |
| Pretrain A start, gradual unfreezing | 0.960 (0.924 to 0.979) | 0.949 (0.933 to 0.973) | 0.916 (0.902 to 0.939) | 0.887 (0.879 to 0.900) |

Mean over the three splits, range in brackets. Per-split values are in `reports/kakuma_summary.json`.

Paired difference on the same tiles, gradual unfreezing minus COCO start:

| Split | val AP50 | val F1 | test AP50 | test F1 |
|---|---|---|---|---|
| s0 | +0.652 | +0.529 | +0.651 | +0.481 |
| s1 | +0.400 | +0.395 | +0.301 | +0.256 |
| s2 | +0.006 | +0.100 | +0.041 | +0.161 |
| mean | +0.352 | +0.341 | +0.331 | +0.300 |

* The pretrained start beats the COCO start on every split on both validation and test; the gain is far above the 0.03 noise level on two splits; on the third (s2) it is +0.006 validation AP50 and +0.041 test AP50.
* Training on the split adds almost nothing on top of the pretrained weights: gradual unfreezing scores test AP50 0.916 against 0.910 for the pretrained weights as they are, and test F1 0.887 against 0.883. The COCO start with 150 to 170 tiles is unstable across splits (test AP50 0.288 to 0.866).
* What this setup shows: pretrain A already contains 935 training tiles from the same camps (other source tiles of Kakuma and Kalobeyei, same sensor and ground resolution). The held-out tiles are unseen, but the area is not new to the pretrained weights, and the pretrain checkpoint was chosen on these held-out tiles. The result therefore measures the value of pretraining on similar imagery, not on an area absent from the pretraining data. Freetown, which pretrain A never saw, is the unseen-area case (section 1).
* Empty tiles are used as staged (about one empty tile per panel tile in the source set), not re-weighted, so precision and F1 compare runs within this benchmark only.

## Recommendation for the fAIr fine-tune defaults
Keep the COCO start as the default: on an area the pretraining data does not cover (Freetown, 10%, three seeds) the pretrained start with gradual unfreezing is within noise of it (AP50 differences of about 0.015 and 0.013), while its large Kakuma gain comes from pretraining on the same camps and is already present without any fine-tuning; use the pretrained start with gradual unfreezing only when a pretrained checkpoint covers imagery of the same kind as the mapper's area.

## Run
```bash
pip install -r requirements.txt                      # after torch and torchvision for your GPU
python scripts/stage_data.py --from <folder with yolo_freetown, yolo_freetown_f10>   # brings the Freetown dataset and its 10% subset into data/
python scripts/run_trials.py --size f10 --arms coco_lr1e-3 gradual --seeds 1 2     # about 40 minutes on a 6 GB GPU; needs yolo11s.pt in this folder
python scripts/run_trials.py --size f10 --summarize

# the Kakuma adaptation sets come from pretrain set A (built by trial D, first_pass/build_pretrain_set.py)
python scripts/build_kakuma_adaptation_sets.py --source <pretrain set A folder> --out data/kakuma_adapt
python scripts/run_kakuma_trials.py                  # about 20 minutes
python scripts/run_kakuma_trials.py --summarize
python -m pytest tests -q
```
Seed 0 of the 10% arm (`eval_*_f10_s0.json`) comes from the trial D folder. Data, `yolo11s.pt` and the run checkpoints are not included.
