# Solar Panels: Transfer of the RF-DETR candidates to an unseen area (Kakuma)

Question: how do the Freetown-trained RF-DETR checkpoints behave on imagery from an area they never saw, as they are and after a short fine-tune? The check uses the three Kakuma and Kalobeyei adaptation splits of `few_tile_adaptation_check`, so the numbers sit next to that task's YOLO11s results. Three checkpoints are scored zero-shot: the client RF-DETR-S, the RF-DETR-S hard-negative fine-tune (`rfdetr_zoom_degradation_training`, the accuracy candidate) and RF-DETR-N 384 (`rfdetr_online_degradation_and_nano`, the CPU candidate); the two candidates are then fine-tuned on each split, with RF-DETR-S trained from the COCO base on the same tiles as the "no Freetown pretraining" reference.

## What is here
| Path | Content |
|---|---|
| `scripts/run_kakuma_transfer.sh` | The whole check in order: convert the three splits, zero-shot scoring of the three checkpoints, the two fine-tunes and the COCO-start reference per split |
| `scripts/kakuma_summary.py` | Builds the comparison tables (mean and range over the splits, every split on its own, split sizes) from the 18 reports |
| `scripts/train_rfdetr.py`, `evaluate_rfdetr.py`, `convert_yolo_to_coco.py` | The trainer, scorer and dataset converter of the training tasks; changes here: the converter takes `--replace` and checks the positive-tile count as well, the trainer needs the COCO base weights only without `--init`, and every script stops with a message on a missing or inconsistent input |
| `weights/rfdetr_s_512_s0_client_config.json` | The client's training config, the recipe every training here starts from (the COCO-start reference uses it as is, the fine-tunes override epochs and learning rate) |
| `reports/kakuma/eval_<start>_<split>.json` | 18 reports: `zs_client_s`, `zs_hardneg_s`, `zs_n384` (zero-shot) and `ft_hardneg_s`, `ft_n384`, `ft_coco_s` (trained on the split) on `s0`, `s1`, `s2`; each with the split counts checked against the manifest, the confidence chosen on the split's validation tiles, and the validation and test blocks |
| `reports/kakuma/kakuma_summary.json`, `kakuma_summary.md` | The tables below, generated from the reports |
| `reports/kakuma/manifest_<split>.json` | The manifest of each converted split (tile, positive-tile and box counts of train, validation and test), copied there by the run script; the training counts come from here |
| `reports/eval_client_512.json`, `eval_zoomft_hardneg.json`, `eval_rfdetr_n_384_online40_fix.json` | The three checkpoints' Freetown protocol reports, where they come from |
| `runs/kakuma_<split>_<start>/` | `metrics.csv` and the two training configs of the nine trainings (all with seed 0) |
| `tests/` | Plumbing tests: the scorer, the summary script on synthetic reports and on the committed ones, the run script, clear messages without data |
| `EVALUATION_PROTOCOL.md`, `configs/eval.yaml` | Scoring rules and the shared evaluation settings |

## Setup
* **Tiles.** The Kakuma and Kalobeyei camp tiles that pretrain set A of the YOLO work held out: 256 px at 4.97 cm/px (12.7 m on the ground against 18.9 m for a Freetown tile), panels merged at 0.5 m. `few_tile_adaptation_check/scripts/build_kakuma_adaptation_sets.py` writes three splits; in each, whole source tiles go to train, validation or test, so chips of one source image are never on both sides, and the test tiles differ between splits.
* **Split sizes.** Training 158 / 152 / 166 tiles (112 / 83 / 111 with panels), validation 45 / 64 / 33 tiles, test 66 / 53 / 70 tiles with 35 / 34 / 36 panel tiles and 40 / 35 / 39 boxes (s0 / s1 / s2); the validation and test counts are in every report's `splits` block, the training counts in `reports/kakuma/manifest_<split>.json`, and `kakuma_summary.py` prints all of them (`reports/kakuma/kakuma_summary.md`); they match the split sizes stated in `few_tile_adaptation_check`, where the splits were built. `convert_yolo_to_coco.py` rewrites each split into the COCO layout and the scorer checks the counts against the manifest.
* **Scoring.** The protocol scorer at the tiles' own zoom (labelled `z21` in the reports, the scorer's name for the undegraded tile; the degraded blocks `z20` to `z18` are also written but not used here): AP50, and P, R, F1 at the confidence chosen on the split's validation tiles from the protocol grid. Empty tiles are used as staged (about one empty tile per panel tile; `neg_scale` 1, no re-weighting), so precision and F1 compare starts within this benchmark only, not with the Freetown numbers.
* **Starts.** Zero-shot: the Freetown checkpoint as it is, no training on the split. Fine-tuned: 10 epochs at lr 2e-5 from the candidate on the split's training tiles, every epoch kept, best epoch by validation mAP. COCO-start reference: RF-DETR-S from the COCO base weights with the client recipe (20 epochs, patience 5; early stopping ended the three runs after 13, 15 and 11 epochs) on the same tiles. Every training uses seed 0, one run per split, so the range over splits mixes split and seed effects.

## Results
Mean over the three splits, range in brackets. Test false-positive boxes are counted on the empty test tiles (31 / 19 / 34).

| Start | val AP50 | val F1 | test AP50 | test F1 | test FP boxes |
|---|---|---|---|---|---|
| RF-DETR-S client checkpoint, zero-shot | 0.620 (0.575 to 0.696) | 0.610 (0.547 to 0.653) | 0.641 (0.589 to 0.696) | 0.541 (0.474 to 0.659) | 1.3 |
| RF-DETR-S hard-negative fine-tune, zero-shot | 0.530 (0.440 to 0.645) | 0.532 (0.460 to 0.612) | 0.533 (0.461 to 0.608) | 0.473 (0.434 to 0.542) | 0.7 |
| **RF-DETR-N 384, zero-shot** | 0.767 (0.629 to 0.880) | 0.761 (0.607 to 0.842) | **0.753** (0.640 to 0.823) | **0.705** (0.617 to 0.795) | 0.3 |
| RF-DETR-S hard-negative fine-tune, 10 epochs on the split | 0.973 (0.959 to 0.982) | 0.951 (0.938 to 0.968) | 0.949 (0.911 to 0.987) | 0.911 (0.876 to 0.933) | 0.3 |
| RF-DETR-N 384, 10 epochs on the split | 0.969 (0.951 to 1.000) | 0.962 (0.918 to 1.000) | 0.947 (0.925 to 0.975) | 0.925 (0.897 to 0.941) | 0.3 |
| RF-DETR-S from the COCO base, client recipe on the split | 0.996 (0.988 to 1.000) | 0.976 (0.959 to 1.000) | 0.970 (0.927 to 0.992) | 0.925 (0.881 to 0.955) | 0.3 |

Per split (confidence chosen on the split's validation tiles):

| Start | split | conf | val AP50 | val F1 | test AP50 | test F1 | test FP boxes |
|---|---|---|---|---|---|---|---|
| Client S, zero-shot | s0 / s1 / s2 | 0.05 / 0.25 / 0.2 | 0.696 / 0.588 / 0.575 | 0.653 / 0.547 / 0.629 | 0.589 / 0.638 / 0.696 | 0.474 / 0.491 / 0.659 | 3 / 0 / 1 |
| Hard-negative S, zero-shot | s0 / s1 / s2 | 0.05 / 0.15 / 0.1 | 0.645 / 0.505 / 0.440 | 0.612 / 0.460 / 0.524 | 0.530 / 0.461 / 0.608 | 0.434 / 0.444 / 0.542 | 1 / 1 / 0 |
| N 384, zero-shot | s0 / s1 / s2 | 0.25 / 0.25 / 0.3 | 0.880 / 0.629 / 0.793 | 0.842 / 0.607 / 0.833 | 0.640 / 0.823 / 0.797 | 0.617 / 0.795 / 0.703 | 1 / 0 / 0 |
| Hard-negative S, 10 epochs | s0 / s1 / s2 | 0.3 / 0.6 / 0.7 | 0.959 / 0.982 / 0.978 | 0.947 / 0.938 / 0.968 | 0.911 / 0.949 / 0.987 | 0.876 / 0.923 / 0.933 | 1 / 0 / 0 |
| N 384, 10 epochs | s0 / s1 / s2 | 0.4 / 0.6 / 0.3 | 1.000 / 0.955 / 0.951 | 1.000 / 0.918 / 0.968 | 0.942 / 0.925 / 0.975 | 0.897 / 0.941 / 0.938 | 1 / 0 / 0 |
| S from COCO base | s0 / s1 / s2 | 0.15 / 0.7 / 0.3 | 1.000 / 0.988 / 1.000 | 1.000 / 0.959 / 0.970 | 0.927 / 0.990 / 0.992 | 0.881 / 0.955 / 0.940 | 1 / 0 / 0 |

Where the three checkpoints start from, on Freetown (test, native zoom; AP50 plain, F1 with the empty-tile false positives `neg_scale` re-weighted): client S AP50 0.905 / F1 0.829, hard-negative S 0.896 / 0.821, N 384 0.894 / 0.802. For reference, YOLO11s on the same Kakuma splits (`few_tile_adaptation_check`) reached test AP50 0.59 / F1 0.59 from the COCO start and 0.92 / 0.89 with Kakuma already in its pretraining.

## Findings
* **RF-DETR-N 384 transfers best zero-shot.** Test AP50 0.75 and F1 0.71 on an area it never saw, against 0.64 / 0.54 for the client checkpoint and 0.53 / 0.47 for the hard-negative fine-tune, with the fewest false boxes, and the best of the three on every split's validation tiles too. The chosen thresholds (0.25 to 0.3) are close to its Freetown operating point (0.5); the two S checkpoints need 0.05 to 0.25 to find the Kakuma panels at all.
* **Hard negatives make RF-DETR-S conservative on a new area.** The fine-tune that removed its coarse-zoom false positives on Freetown's empty tiles costs it 0.11 AP50 zero-shot against the client checkpoint it was trained from. It recovers fully once it sees a few tiles.
* **A few hundred labelled tiles bring either candidate to about 0.95.** After 10 epochs on 150 to 170 Kakuma tiles both candidates reach test AP50 0.95 and F1 0.91 to 0.93, the same as training RF-DETR-S from the COCO base on those tiles (0.97 / 0.93) and the same as YOLO11s with Kakuma in its pretraining (0.92 / 0.89). Freetown pretraining does not hurt and does not help once the model is trained on the new area; it helps only before (zero-shot). The validation-to-test gap is small, the validation AP50 rises by under 0.005 per epoch over the last three epochs (`runs/*/metrics.csv`, best epoch often the last), and the false boxes do not grow, so this is not overfitting to the split.

## Limits of this check
One unseen area; one training run per split, all with seed 0; the client checkpoint is scored zero-shot only (the fine-tunes start from the two candidates); 53 to 70 test tiles per split, so a difference under about 0.05 AP50 between two starts is not a difference; empty tiles not re-weighted, so F1 is not comparable with the Freetown F1; the COCO-start reference exists for RF-DETR-S only, not for N; and Freetown itself was not re-scored after the Kakuma fine-tunes, so forgetting is not measured.

## Run
```bash
pip install -r requirements.txt                       # after torch and torchvision for your GPU
python -m pytest tests -q
bash scripts/run_kakuma_transfer.sh                   # convert the three splits, zero-shot, fine-tunes, COCO-start reference (about 3 GPU hours)
python scripts/kakuma_summary.py                      # the tables above from reports/kakuma
```
The run script expects the three splits at `../few_tile_adaptation_check/data/kakuma_adapt/<s0|s1|s2>` (built by that task's `build_kakuma_adaptation_sets.py`) or in the folder named by `KAKUMA_SPLITS`; the client checkpoint `weights/rfdetr_s_512_s0_client.pth` and the COCO base weights `weights/rf-detr-small.pth` and `weights/rf-detr-nano.pth` (the files rfdetr downloads on first use) in `weights/`, next to the committed client config; and the two candidate checkpoints `runs/zoomft_hardneg/checkpoint_best_total.pth` and `runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth` as the training tasks leave them. It converts each split afresh (`--replace`, so a rebuilt split is never shadowed by a stale conversion), sets the Kakuma tile size (12.7 m) and `neg_scale` 1 in each converted manifest, and ends with the summary tables. Every script answers `--help` and stops with a message when the data, the weights or the reports it needs are missing. One job at a time on a 6 GB GPU.

Not included: the Kakuma splits and their COCO conversions (rebuilt as above), the COCO base weights, the three Freetown checkpoints (121 to 127 MB, in the training tasks) and the nine Kakuma checkpoints (`runs/kakuma_*/checkpoint_best_total.pth`, 121 to 127 MB each). They are not committed because of their size; available on request, or rebuilt with the commands above.
