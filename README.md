# fair_solar

Rooftop solar panel detection in RGB aerial imagery for HOT's [fAIr](https://github.com/hotosm/fAIr) platform. The
model is an [RF-DETR](https://github.com/roboflow/rf-detr) Nano (384 px input, one class) fine-tuned on OpenAerialMap
imagery of Freetown, Sierra Leone, with OpenStreetMap solar generator labels. This library holds what the fAIr model
pack `rfdetr_n_solar_panels` calls: chip reading, the numpy pre- and post-processing of the exported ONNX graph,
georeferencing of the boxes, the spatial train/validation split, fine-tuning through `rfdetr`, evaluation and the
ONNX export. Predictions are a GeoJSON FeatureCollection of box polygons with `class` (always 1) and `confidence`.

The model, the comparison with other detectors and the evaluation reports come from the Omdena x HOT solar panel
challenge; the task deliveries are on the `solar/*` branches of this repository.

## Install

The library is installed from GitHub, not PyPI. Replace `<ref>` with a release tag or a commit SHA.

```bash
pip install "fair-solar @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-Solar-Panels@<ref>"         # serving only, no torch
pip install "fair-solar[train] @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-Solar-Panels@<ref>"  # adds training and export
```

The serving core depends on numpy and rasterio only; install `onnxruntime` next to it to build the session that
`predict_directory` takes (the `test` extra includes it). The `train` extra pins `rfdetr==1.12.1` with the torch
build the published weights were trained with (`torch==2.14.1`); GPU wheels come from the PyTorch index
(`--extra-index-url https://download.pytorch.org/whl/cu126`), as the pack's Dockerfile does.

## Layout

| Module | Needs | What it does |
| --- | --- | --- |
| `fair_solar.params` | nothing | The ten hyperparameters a fAIr item declares (defaults, ranges, parsing) and the fixed part of the recipe. |
| `fair_solar.tiles` | nothing | `OAM-<x>-<y>-<z>` chip names, Web Mercator tile frames, the spatial block split. |
| `fair_solar.inference` | numpy, rasterio | `read_chip`, `preprocess`, `decode`, `postprocess`, `predict_directory`: chips through an ONNX session to EPSG:4326 box polygons. |
| `fair_solar.evaluation` | numpy | Precision, recall, F1 (micro, IoU 0.5, at the confidence threshold) and AP50 of a session on labelled chips. |
| `fair_solar.training` | `train` extra | Labels to pixel boxes, Roboflow-COCO export, `rfdetr` fine-tuning, checkpoint bytes, ONNX export. |

## Model

- RF-DETR Nano: a DINOv2-small windowed backbone and a lightweight deformable-attention transformer decoder with 300
  object queries, one class (`solar_panel`). The ONNX graph (`rfdetr` exporter, opset 17, static batch 1) takes
  `input`, a float32 `1 x 3 x 384 x 384` ImageNet-normalised RGB chip, and returns `dets` (`1 x 300 x 4`, normalised
  `cx, cy, w, h`) and `labels` (`1 x 300 x 2`, raw logits; column 0 is the solar-panel class, column 1 RF-DETR's unused
  no-object slot).
- Pre-processing: bilinear resize of the chip to 384 px (half-pixel centres, no antialiasing, as torchvision does),
  `/255`, ImageNet normalisation. Post-processing: per-query sigmoid, the `max_detections` best query/class pairs, the
  solar-panel class above `confidence_threshold` (strictly greater), boxes clipped to the chip and georeferenced
  through the chip's affine transform to EPSG:4326. Both halves are checked against `rfdetr`'s own exported-runtime
  helpers in the tests, so the serving path cannot drift from the training stack.
- DETR queries do not produce duplicate boxes, so there is no non-maximum suppression: the confidence threshold is
  the one knob against false positives.
- A chip without a CRS falls back to the Web Mercator tile frame of its `OAM-<x>-<y>-<z>` name. Any chip size is
  accepted and resized to 384 px.

## Weights

The base checkpoint and its ONNX export are on Hugging Face:
[`HeidiAhmed/rfdetr-n-solar-panels`](https://huggingface.co/HeidiAhmed/rfdetr-n-solar-panels) (the fAIr item pins
the commit and the SHA-256 of both files). They start from Roboflow's COCO-pretrained RF-DETR Nano weights
(Apache-2.0) and were trained on the Freetown train split of
[`hotosm/fAIr-guru-td-solar`](https://huggingface.co/datasets/hotosm/fAIr-guru-td-solar) only; the validation split
made every choice (epoch, confidence threshold) and the test split was read once.

Recipe of the published weights: 40-epoch cosine schedule with EMA and early stopping on the EMA validation AP
(patience 10, stopped after 12 epochs), batch 4 with 4 accumulation steps, AdamW, seed 0, multi-scale training,
horizontal and vertical flips, and an online zoom degradation (each epoch every tile is downsampled by 2, 4 or 8 and
resized back, so the model also learned what zoom 20, 19 and 18 imagery looks like).

Freetown test split (960 tiles, 383 with panels, 657 boxes), confidence 0.5 chosen on the validation split, IoU 0.5.
Zoom 20 to 18 are the same tiles degraded by 2, 4 and 8:

| Zoom        | AP50  | F1    | Precision | Recall |
| ----------- | ----- | ----- | --------- | ------ |
| 21 (native) | 0.894 | 0.802 | 0.80      | 0.80   |
| 20          | 0.897 | 0.801 | 0.80      | 0.80   |
| 19          | 0.864 | 0.772 | 0.82      | 0.73   |
| 18          | 0.714 | 0.603 | 0.81      | 0.48   |

False positives on the 577 empty test tiles at zoom 21: 14.6 per km². Recall on panels under 16 px is 0.31; almost
all of those are panels cut by the tile edge. On an area never seen in training (Kakuma, Kenya, 5 cm per pixel, mean
of three splits) the zero-shot AP50 is 0.753 and F1 0.705; after fine-tuning 10 epochs at learning rate 2e-5 on 150
to 170 labelled tiles, AP50 0.947 and F1 0.925. Those two numbers set the fine-tuning defaults.

## Fine-tuning

`fair_solar.training` continues from the base weights through `rfdetr`'s own trainer (AdamW, step schedule, EMA,
Hungarian matching losses), so a fine-tune is the recipe that produced the base weights, minus the zoom degradation
and the vertical flips. `labels_for_chips` projects label polygons into each chip, cuts them to the chip and boxes
them; a box is kept when both sides are at least 3 px (the Freetown conversion rule). `write_coco_dataset` writes the
Roboflow COCO layout `rfdetr` expects; unlabelled chips stay in both splits, where they count against precision. The
best checkpoint by validation AP (EMA or regular weights) is returned by `checkpoint_bytes` with run-specific paths
removed from its `args`, loadable with `torch.load(..., weights_only=True)`.
RF-DETR also records train and validation loss for each epoch in `metrics.csv`; `loss_history` reads these values
for the model's training chart in fAIr.

Declared hyperparameters (`params.TRAINING_DEFAULTS`, `params.INFERENCE_DEFAULTS`): epochs 10, batch size 4,
learning rate 2e-5 (encoder 1.5x), validation ratio 0.2, split block 4 tiles, no early stopping, `samples_per_epoch`
0 (every train chip), confidence threshold 0.5, 300 detections per chip. Fixed by the library
(`params.FIXED_TRAINING`): 4 accumulation steps (effective batch 16), weight decay 1e-4, split seed 42, EMA on,
horizontal flips on, multi-scale on. A caller may pass a fixed key to override it; the tests do, to train on CPU.

The train and validation chips are split in spatial blocks of 4 x 4 OAM tiles (`tiles.spatial_split`), because
neighbouring chips share rooftops and panels cut at chip borders. `evaluation.score_session` reports box precision,
recall and F1 at IoU 0.5 with the inference confidence threshold, counts pooled over all chips (micro), plus AP50,
through the exported ONNX and the same decoding that serves predictions.

## Limitations

- Trained on one city at one ground resolution. Zero-shot accuracy elsewhere is lower (Kakuma: F1 0.705 against
  0.802 at home) and a few dozen labelled tiles of the new area recover most of it.
- Zoom 21 and 20 give full accuracy, zoom 19 a small loss; at zoom 18 recall halves and only large arrays are found.
  The degradation used in training and evaluation is synthetic (downsampling of zoom-21 tiles), not real coarse
  imagery.
- Panels cut by the tile edge (under about 16 px) are mostly missed.
- Boxes, not outlines: the output is an axis-aligned box per panel array.
- One training seed; the seed noise of this model family is about 0.01 AP50 and 0.05 F1 at native zoom.
- A fine-tune does not apply the zoom degradation of the base run (fine-tuned weights are tuned to the zoom of the
  training chips) nor its vertical flips.

## Tests

```bash
pip install -e ".[train,test]"
pytest            # the fine-tune test trains one CPU epoch on 16 toy chips (a few minutes)
ruff check src tests
```

Without the `train` extra the tests that need `rfdetr` are skipped.

## Citation

Robinson, I. et al. (2025). RF-DETR: Neural Architecture Search for Real-Time Detection Transformers.
https://arxiv.org/abs/2511.09554

## Licence

- Code: Apache-2.0 (see `LICENSE`).
- Weights: Apache-2.0 (RF-DETR code and the COCO base weights are Apache-2.0). Training imagery: OpenAerialMap,
  CC-BY-4.0. Training labels: (c) OpenStreetMap contributors, ODbL-1.0.
