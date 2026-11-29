# Solar Panels: DEIM-D-FINE-S challenger test

Question: does the one detector outside the RF-DETR family with a published recipe gain that could clear our noise floor (DEIM's Dense O2O matching: mosaic and mixup for the first half of training) beat RF-DETR-S on the Freetown benchmark, at a quarter of the FLOPs (16 against 60 GFLOPs at 512 px)?

Model: DEIM on the D-FINE-S / HGNetv2-B0 network (github.com/ShihuaHuang95/DEIM, Apache-2.0, commit 09d35d5), 10.2 M parameters, fine-tuned from the authors' COCO checkpoint (Google Drive id `1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC`, 41.9 MB; the Objects365-pretrained weights they publish exist only for the X model, so this is a COCO-to-Freetown fine-tune like every RF-DETR row). Input 512 px like the RF-DETR rows, batch 4 (6 GB GPU), 16 epochs, flat-cosine learning rate, EMA, mixed precision, class heads re-initialised for one class. Scoring follows `EVALUATION_PROTOCOL.md` with a scorer that mirrors the RF-DETR one line for line: the confidence is chosen on validation at native zoom, test is scored once at zoom 21 to 18, empty tiles are re-weighted, and the report has the same layout as the RF-DETR reports, so the row is directly comparable with the RF-DETR rows of `rfdetr_s_checkpoint_review`, `rfdetr_zoom_degradation_training` and `rfdetr_online_degradation_and_nano`.

Two shims were needed to run the framework on this machine, both kept with the folder: torchvision 0.26 dispatches v2 transforms through `transform()` and `make_params()`, where DEIM's `PadToSize`, `ConvertBoxes` and `ConvertPILImage` still define the old `_transform()` and `_get_params()`, so `deim/patches/torchvision_0.21_transform_hooks.diff` adds aliases (seven lines, no behaviour change); and when the base environment carries a tensorflow built for numpy 1.x, tensorboard tries to import it and crashes, which the empty `tensorboard/compat/notf.py` switch that tensorboard documents turns off (kept as `deim/patches/tensorboard_compat_notf.py`). Data: `deim/configs/freetown_detection.yml` points at the COCO layout written by `scripts/convert_yolo_to_coco.py`; with `remap_mscoco_category` off DEIM uses the category id as the label, so id 0 with `num_classes: 1` needs no remapped copy of the annotations, and empty tiles load as images without boxes (checked: a batch of empties trains). A 2-epoch smoke test on 64 + 64 tiles ran on CPU and on the GPU before the full run.

## What is here
| Path | Content |
|---|---|
| `deim/configs/freetown_detection.yml` | Dataset block: COCO layout, one class, no category remap, train and validation loaders |
| `deim/configs/deim_dfine_s_512_freetown.yml` | The run config: includes the upstream `deim_hgnetv2_s_coco.yml` from the clone at `deim/DEIM` and the dataset block, then every delta listed below (60-epoch schedule as launched) |
| `deim/configs/deim_dfine_s_512_freetown_16ep.yml` | The 16-epoch overlay (includes the file above): epochs, flat phase, augmentation policy, `stop_epoch` |
| `deim/configs/smoke.yml` | 2-epoch plumbing check on 64 + 64 tiles |
| `deim/patches/torchvision_0.21_transform_hooks.diff` | The transform-hook aliases, applied to the clone with `git apply` |
| `deim/patches/tensorboard_compat_notf.py` | The tensorboard shim: the empty `compat/notf.py` module that turns off the tensorflow import, copied into the DEIM environment |
| `deim/make_smoke_subsets.py` | Writes the two smoke annotation files (48 + 16 and 32 + 32 tiles, images referenced in place) |
| `deim/run_deim.sh` | Smoke test, the 16-epoch run, protocol scoring and CPU latency, in order |
| `deim/runs/deim_dfine_s_512/log.txt` | One line per epoch: training losses, validation COCO metrics, parameter count |
| `scripts/evaluate_deim.py` | Protocol scorer for a DEIM checkpoint, same output layout as `scripts/evaluate_rfdetr.py` plus `config`, `epoch`, `params` |
| `scripts/evaluate_rfdetr.py` | The RF-DETR scorer; `evaluate_deim.py` reuses its zoom degradation and COCO reading, `cpu_latency.py` its predict path |
| `scripts/validation_by_zoom.py` | Adds the validation-at-every-zoom block (`val`) and the split-count check (`splits`) to an older report, reusing its confidence and inference size |
| `scripts/cpu_latency.py` | CPU ms per tile at batch 1 for either model, merged into `reports/cpu_latency.json` |
| `scripts/convert_yolo_to_coco.py` | Rewrites the staged YOLO Freetown split into the COCO layout both frameworks read |
| `reports/eval_deim_dfine_s_512.json` | The report: the split counts checked against the manifest (`splits`), the confidence chosen on validation, the validation block at every zoom (`val`) and the test block (`test`), each zoom with AP50, weighted AP50, P, R, F1, recall by size, false boxes and ms per tile |
| `reports/eval_client_512.json` | The client RF-DETR-S checkpoint under the same scorer, the reference row |
| `reports/cpu_latency.json` | CPU latency of the DEIM checkpoint and of the client RF-DETR-S |
| `configs/eval.yaml`, `solar_modeling/` | Scoring settings and metrics shared with every other trial |
| `tests/` | Plumbing tests: scorer metrics, zoom degradation, config files, clear messages without data or without the clone |
| `EVALUATION_PROTOCOL.md` | Scoring rules |

## Config deltas against the upstream `deim_hgnetv2_s_coco.yml`
| Setting | DEIM-S COCO | Here | Why |
|---|---|---|---|
| input / eval size | 640 | 512 (train Resize, collate `base_size`, `eval_spatial_size`) | the RF-DETR rows are 512 on a 256 px source |
| multi-scale | 480 to 800 around 640 | 384 to 640 around 512 | follows `base_size` |
| mosaic tile size | 320 (4 tiles to 640) | 256 (4 native tiles to 512) | tiles are 256 px, no resampling before the mosaic |
| batch | 32 (4 GPUs x 8) | 4, no gradient accumulation (the trainer has none) | 6 GB GPU |
| epochs | 132 | 16 (launched as 60, cut after epoch 4, see below) | 2,164 iterations per epoch |
| Dense O2O schedule | mosaic + mixup epochs 4-63, plain augmentation to 119, none 120-131 | mosaic (p 0.5) + mixup (p 0.5) epochs 2-7, plain 8-13, none 14-15 (`stop_epoch` 14) | the paper's recipe scaled: strong augmentation for the first half, two no-augmentation epochs at the end |
| learning-rate schedule | flat-cosine, warm-up 2000 iterations, flat to 64, minimum x0.5 | flat-cosine, warm-up 1000 iterations, flat to 9 (DEIM's 2 + 14 // 2), minimum x0.5 | same shape, scaled to 16 epochs |
| learning rate | 4e-4 model, 2e-4 backbone | 1e-4 model, 2e-5 backbone | batch 4 and a pretrained backbone; the RF-DETR recipe also uses 1e-4 |
| EMA | 0.9999, 1000 warm-ups | unchanged | |
| mixed precision | `--use-amp` | `--use-amp` | |
| evaluation | every epoch, best on validation mAP50-95 (stage 1 and stage 2 files) | unchanged | the scorer takes `best_stg2.pth` if the no-augmentation stage improved (it did: epoch 15), else `best_stg1.pth` |
| initialisation | from scratch (HGNetv2-B0 backbone pretrained) | `-t deim_dfine_s_coco.pth`, class heads re-initialised for one class | fine-tune, like every RF-DETR row |
| flips | horizontal | horizontal (DEIM registers no vertical flip) | one difference from the RF-DETR recipe, which flips both ways |

## Schedule
The run was launched with the 60-epoch config. Its first four epochs took 31 minutes each (0.7 to 0.84 s per iteration at batch 4; the loss and matching code keep one CPU core busy while the GPU is 35 to 45 % busy), a 31-hour projection for 60 epochs on a GPU other runs also needed, so the run was stopped after epoch 4 and resumed from `last.pth` with the 16-epoch overlay. DEIM computes the flat-cosine learning rate from the global iteration against the totals in the config, and epochs 0 to 4 sit in the flat phase of both schedules (warm-up 1000 iterations, then the base rate; mosaic and mixup from epoch 2 in both), so the resumed run has the learning-rate and augmentation history a fresh 16-epoch run would have had. From epoch 4 on, with the machine otherwise idle, the speed doubled (0.29 to 0.37 s per iteration, 13.8 minutes per epoch; epochs 5 to 15 took 2 h 32), which would still have been 14 hours for 60 epochs. `deim/run_deim.sh` runs the 16-epoch config in one go.

Validation mAP50-95 per epoch (`deim/runs/deim_dfine_s_512/log.txt`): 0.469, 0.516, 0.482, 0.476, 0.476 (epochs 0 to 4; the drop at epoch 2 is the mosaic and mixup stage starting), 0.480, 0.480, 0.489, 0.503, 0.516, 0.522, 0.524, 0.527, 0.528, 0.530, 0.534 (epoch 15, the best; validation AP50 0.806). The curve was still rising by about 0.002 per epoch at the end, inside the noise floor per epoch, and the RF-DETR runs on the same tiles peak at epoch 2 to 5, so a longer schedule is not where the comparison below would turn. DEIM's best validation mAP50-95 (0.534) equals RF-DETR-S's (0.536 to 0.538 in `rfdetr_online_degradation_and_nano`); the protocol numbers on the test tiles do not follow.

## Results on the Freetown test split
Confidence 0.5, chosen on validation (validation F1 0.608 at that confidence; the RF-DETR checkpoints choose theirs at 0.62 to 0.69 on the same tiles, so the gap is visible before the test split is read). The RF-DETR rows are the reports of the sibling tasks under the same scorer; CPU ms per tile is from `reports/cpu_latency.json` (batch 1, 100 test tiles, 8 threads, eager PyTorch for both, nothing else running; the RF-DETR-S rows share one network, so the client measurement stands for all of them).

| Checkpoint | conf | AP50 z21 | F1 z21 | P z21 | R z21 | R under 16 px | false boxes z21 | AP50 z18 | F1 z18 | macro AP50 | macro F1 | CPU ms per tile |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Client RF-DETR-S | 0.6 | 0.905 | 0.829 | 0.839 | 0.819 | 0.465 | 2 | 0.356 | 0.210 | 0.716 | 0.569 | 306 |
| Baseline rerun, client recipe (`rfdetr_zoom_degradation_training`) | 0.6 | 0.899 | 0.783 | 0.806 | 0.761 | 0.291 | 3 | 0.395 | 0.120 | 0.744 | 0.568 | 306 |
| Zoom fine-tune (`rfdetr_zoom_degradation_training`) | 0.6 | 0.908 | 0.824 | 0.838 | 0.810 | 0.419 | 2 | 0.781 | 0.593 | 0.868 | 0.731 | 306 |
| Zoom-augmented from scratch (`rfdetr_zoom_degradation_training`) | 0.5 | 0.910 | 0.822 | 0.804 | 0.840 | 0.488 | 3 | 0.816 | 0.581 | 0.881 | 0.747 | 306 |
| Hard-negative fine-tune (`rfdetr_zoom_degradation_training`) | 0.5 | 0.896 | 0.821 | 0.798 | 0.845 | 0.477 | 3 | 0.790 | 0.665 | 0.863 | 0.768 | 306 |
| RF-DETR-N 384, online degradation (`rfdetr_online_degradation_and_nano`) | 0.5 | 0.907 | 0.817 | 0.804 | 0.831 | 0.488 | 3 | 0.541 | 0.420 | 0.802 | 0.707 | not measured |
| DEIM-D-FINE-S 512, 16 epochs, Dense O2O | 0.5 | 0.880 | 0.725 | 0.648 | 0.822 | 0.372 | 9 | 0.303 | 0.174 | 0.656 | 0.467 | 209 |

DEIM per zoom (test split, 960 tiles, 657 boxes, 577 empty tiles):

| Zoom | AP50 | weighted AP50 | P | R | F1 | R under 16 px | false boxes on empty tiles |
|---|---|---|---|---|---|---|---|
| 21 | 0.880 | 0.785 | 0.648 | 0.822 | 0.725 | 0.372 | 9 |
| 20 | 0.823 | 0.575 | 0.479 | 0.717 | 0.574 | 0.128 | 19 |
| 19 | 0.617 | 0.286 | 0.382 | 0.411 | 0.396 | 0.000 | 17 |
| 18 | 0.303 | 0.160 | 0.549 | 0.104 | 0.174 | 0.000 | 2 |

Macro over zooms is the mean of the four per-zoom values (box AP50 0.656, box F1 0.467). Noise floor from the seed pairs of `rfdetr_zoom_degradation_training`: 0.01 AP50 and 0.05 F1 at native zoom; nothing smaller counts as a difference.

## Selection on validation
Validation (935 tiles, 141 with panels, 794 sampled empty tiles, `neg_scale` 23.2) scored at every zoom like test, at the confidence chosen on native-zoom validation; false-positive boxes are counted on the 794 empty validation tiles. The `val` block of every report holds these numbers next to the `test` block.

| Checkpoint | conf | val AP50 z21 | val F1 z21 | FP boxes z21 | val AP50 z19 | val F1 z19 | FP boxes z19 | val AP50 z18 | val F1 z18 | FP boxes z18 | test AP50 z18 | test F1 z18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Client RF-DETR-S | 0.6 | 0.817 | 0.650 | 4 | 0.622 | 0.345 | 1 | 0.264 | 0.119 | 0 | 0.356 | 0.210 |
| DEIM-D-FINE-S 512 | 0.5 | 0.817 | 0.608 | 6 | 0.434 | 0.204 | 21 | 0.229 | 0.086 | 2 | 0.303 | 0.174 |

The verdict is visible on validation before the test split is read: DEIM ties the client checkpoint on native validation AP50 (0.817) and loses on native F1 (0.608 against 0.650, two more false-positive boxes), on zoom 19 (AP50 0.434 against 0.622, 21 false-positive boxes against 1) and on zoom 18 (AP50 0.229 against 0.264). The test block below is reported once after that reading.

## Findings
* **Native zoom: 2.5 AP50 floors and 2 F1 floors under RF-DETR-S.** AP50 0.880 is 0.025 under the client checkpoint and 0.03 under the from-scratch rows; box F1 0.725 is 0.10 under. The F1 loss is precision: recall at the chosen confidence is 0.822, the same as every RF-DETR row, but precision is 0.648 against 0.80 to 0.84, with 9 false boxes on the 577 empty test tiles against 2 or 3. Recall on the boxes under 16 px (edge fragments) is 0.372 against 0.42 to 0.49 for the RF-DETR rows trained here. The Dense O2O recipe (estimated +0.01 to 0.02 AP50) did not show up in the model it comes bundled with: whatever mosaic and mixup gave, the smaller ImageNet-pretrained backbone (HGNetv2-B0, 10 M parameters) gave back and more against RF-DETR's DINOv2 features on 2,212 positive tiles.
* **Coarse zoom: the client model's level.** Zoom 18 AP50 0.303 and F1 0.174 against the client's 0.356 and 0.210: expected, since this run saw no degraded copies, so the fair comparison there is with the client and baseline rows, not with the fine-tunes. A degradation fine-tune of DEIM would be the next step if its native row were competitive; it is not.
* **CPU: 1.46 times faster, not 3.7.** 209 against 306 ms per tile at batch 1 in eager PyTorch, both unoptimised: inference at batch 1 is overhead-bound on this CPU, and the FLOP ratio (16 against 60 GFLOPs) would only show after ONNX export. RF-DETR-N at 384 px (`rfdetr_online_degradation_and_nano`: 1.75 times faster than S on the GPU at the same native accuracy) is the in-framework route to that saving without the accuracy loss.

## Decision
Out. The accuracy gap at native zoom is two to three noise floors on the metric the client reports, the framework needs a second environment and two shims, and the latency argument is weaker than the FLOP count promised. No further DEIM runs are planned; the folder stays for reproducibility, and the row is in the all-metrics table of `detector_comparison_and_model_choice`.

## Run
Two environments. The RF-DETR scorer and the RF-DETR half of the latency measurement run in the RF-DETR environment of the other task folders (`pip install -r requirements.txt` after torch and torchvision for your GPU). DEIM runs in a second virtual environment created on top of the one that has torch (same torch and torchvision), with its own packages:

```bash
python -m venv --system-site-packages deim-env && deim-env/Scripts/pip install "faster-coco-eval>=1.6.5" calflops transformers "tensorboard>=2.18" gdown
cp deim/patches/tensorboard_compat_notf.py deim-env/Lib/site-packages/tensorboard/compat/notf.py   # only if the base environment has an old tensorflow
git clone --depth 1 https://github.com/ShihuaHuang95/DEIM deim/DEIM && git -C deim/DEIM apply ../patches/torchvision_0.21_transform_hooks.diff
python -m gdown 1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC -O deim/weights/deim_dfine_s_coco.pth
python scripts/convert_yolo_to_coco.py --src data/yolo_freetown --dst data/coco_freetown   # the staged YOLO split of the dataset conversion task
python -m pytest tests -q
bash deim/run_deim.sh                                 # smoke test, 16-epoch run, scoring, CPU latency; about 4 h on a 6 GB GPU
```
The steps of `deim/run_deim.sh` one by one, in the DEIM environment:
```bash
python deim/make_smoke_subsets.py && python deim/DEIM/train.py -c deim/configs/smoke.yml -t deim/weights/deim_dfine_s_coco.pth --seed 0 -d cuda --use-amp --output-dir deim/runs/smoke
python deim/DEIM/train.py -c deim/configs/deim_dfine_s_512_freetown_16ep.yml -t deim/weights/deim_dfine_s_coco.pth --seed 0 -d cuda --use-amp
python scripts/evaluate_deim.py --weights deim/runs/deim_dfine_s_512/best_stg2.pth --config deim/configs/deim_dfine_s_512_freetown_16ep.yml --data-dir data/coco_freetown --out reports/eval_deim_dfine_s_512.json --save-preds reports/preds_deim_dfine_s_512.json
python scripts/cpu_latency.py --model deim --name "DEIM-D-FINE-S 512" --weights deim/runs/deim_dfine_s_512/best_stg2.pth --config deim/configs/deim_dfine_s_512_freetown_16ep.yml
```
and in the RF-DETR environment (needs the client checkpoint in `weights/`):
```bash
python scripts/cpu_latency.py --model rfdetr --name "RF-DETR-S 512 (client)" --weights weights/rfdetr_s_512_s0_client.pth
```
Run the latency measurement with nothing else on the machine; a busy CPU inflates it. One job at a time on a 6 GB GPU: never score beside a training run. The training run of this report was launched with the 60-epoch config and resumed after epoch 4 with the 16-epoch one (the equivalence is explained above); `run_deim.sh` runs the 16-epoch config directly.

Not included: the trained checkpoint `best_stg2.pth` (165 MB) and the saved predictions `preds_deim_dfine_s_512.json` (113 MB), both not committed because of their size; available on request, or rebuilt with the commands above; the DEIM COCO checkpoint (downloaded above); the DEIM clone (cloned and patched above); the smoke subsets (rebuilt by `make_smoke_subsets.py`); the datasets (rebuilt by the conversion script). The client RF-DETR-S checkpoint is the one of `rfdetr_s_checkpoint_review`.
