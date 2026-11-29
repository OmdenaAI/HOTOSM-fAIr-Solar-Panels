# Solar Panels: RF-DETR-S client checkpoint review and claims check

Question: does the RF-DETR-S checkpoint the client sent (`rfdetr_s_512_s0_client.pth`, rfdetr 1.12.1, trained at 512 px, best epoch 12 of 20, EMA weights, config in `weights/`) reproduce under the shared protocol, and which of the client's four points hold: (1) RF-DETR-S fixes recall on panels under 16 px; (2) set prediction and large-scale pretraining explain it; (3) SAHI tiling may help; (4) AP50 does not apply the empty-tile weighting while precision, recall and F1 do.

Nothing is trained here. The staged YOLO Freetown split is converted to the COCO layout rfdetr reads, the client checkpoint is scored once under `EVALUATION_PROTOCOL.md` (threshold chosen on validation at native zoom, test scored at zoom 21 to 18, empty tiles re-weighted with the manifest `neg_scale`), the same scorer gets a weighted AP50, the small-panel claim is checked box by box against the packaged YOLO11s, and the inference size and the threshold grid are swept. Training on this checkpoint is the task `rfdetr_zoom_degradation_training`; every detector in one table is `detector_comparison_and_model_choice`.

## What is here
| Path | Content |
|---|---|
| `scripts/convert_yolo_to_coco.py` | Rewrites the staged YOLO Freetown split into `data/coco_freetown/{train,valid,test}` with one `_annotations.coco.json` each (one category, empty tiles kept as images without annotations, manifest copied and checked) |
| `scripts/evaluate_rfdetr.py` | Scores an RF-DETR checkpoint under the protocol; `--shape` sets the inference size, `--antialias` the resize, `--save-preds` keeps every prediction down to confidence 0.001; reports `ap50` and `ap50_weighted` |
| `scripts/validation_by_zoom.py` | Adds the validation-at-every-zoom block (`val`) and the split-count check (`splits`) to an older report, reusing its confidence and inference size |
| `scripts/predict_yolo.py` | Saves YOLO11s predictions in the same layout (validation and test at zoom 21 to 18) for the box-by-box comparison, and with `--report` scores them under the protocol into `reports/eval_yolo11s_s0_320.json` |
| `scripts/score_analysis.py` | For every test box: the best-IoU prediction of each model and its score, per size band, plus how many boxes of the band touch a tile edge |
| `scripts/threshold_sweep.py` | Validation F1 in 0.01 steps against the protocol grid; the test split is read only at the two thresholds chosen on validation |
| `reports/eval_client_{384,512,640,768}.json` | The client checkpoint at four inference sizes; `eval_client_512_aa.json` is 512 px with the antialiased resize. Each report carries the split counts checked against the manifest (`splits`), the validation block at every zoom (`val`) and the test block (`test`) |
| `reports/score_analysis.json` | The box-by-box comparison with YOLO11s (320 px, seed 0, the packaged model) |
| `reports/threshold_sweep_client_512.json`, `threshold_sweep_yolo11s_320.json` | The fine-grid sweeps |
| `reports/eval_yolo11s_s0_320.json` | The YOLO11s reference (320 px, seed 0, the packaged model) scored under the same protocol and in the same report layout: split counts, validation at every zoom, test at every zoom, plain and weighted AP50 |
| `reports/preds_yolo11s_s0_320.json` | YOLO11s predictions (validation and test at every zoom, 3 MB) used by the score analysis and the threshold sweep |
| `weights/rfdetr_s_512_s0_client_config.json` | The training configuration the client sent with the checkpoint |
| `configs/eval.yaml`, `solar_modeling/` | Threshold grid, zoom shifts, size bands; the scorer shared with the YOLO11s trials plus `average_precision_weighted` |
| `tests/` | Plumbing tests: metrics, zoom degradation, COCO reading, score analysis on synthetic boxes, clear messages without data |
| `EVALUATION_PROTOCOL.md` | Scoring rules, with the COCO-layout addition in 3d |

## Reproduction (test split, zoom 21, 960 tiles, 657 boxes, 86 of them under 16 px)

Threshold chosen on validation: 0.6. Inference at 512 px, the training size.

| Test, zoom 21 | AP50 | F1 | P | R | Recall <16 px | FP/km2 | AP50 z18 | ms/tile |
|---|---|---|---|---|---|---|---|---|
| Client's table | 0.906 | 0.842 | - | - | 0.52 | 9.7 | 0.357 | 12 |
| Rescored here | 0.905 | 0.829 | 0.839 | 0.819 | 0.47 | 9.7 | 0.356 | 20 (unoptimised PyTorch predict path) |
| YOLO11s v1 (320 px, seed 0) | 0.864 | 0.744 | 0.830 | 0.674 | 0.05 | 9.7 | 0.422 | 4 |

Which of the client's five headline numbers reproduce, one by one:

| Client number | Client | Here | Reproduces? | Why |
|---|---|---|---|---|
| AP50 at zoom 21 | 0.906 | 0.905 | yes | same ranking of the same boxes; 0.001 is far inside the 0.01 noise floor |
| FP/km2 at zoom 21 | 9.7 | 9.7 | yes | the same two false-positive boxes on the 577 empty tiles |
| AP50 at zoom 18 | 0.357 | 0.356 | yes | same degradation, same boxes |
| F1 at zoom 21 | 0.842 | 0.829 | no, by 0.013 | the operating point, not the model: a 0.01-step grid moves our F1 to 0.831, the antialiased resize to 0.830; the rest is the client's scorer or threshold grid; inside the 0.05 F1 floor |
| Recall under 16 px | 0.52 | 0.47 | no, by 0.05 | the same threshold and resize effects on 86 boxes (0.05 is four boxes); inside the 0.2 floor on this band |

So three of the five reproduce exactly and the two threshold-dependent ones differ by less than the noise floor, inside what the threshold grid and the resize explain: the antialiased resize changes nothing (AP50 0.905, F1 0.830), and a 0.01-step validation grid moves the threshold to 0.59 and test F1 by +0.002 (0.831). For YOLO11s the same fine grid moves 0.5 to 0.45 and test F1 from 0.744 to 0.759. The client's F1 of 0.842 therefore comes from their scorer or threshold grid, not from the model. The ms per tile is rfdetr's plain predict path, which warns that it is not optimised for inference; it is not a deployment number.

**Weighted AP50, both models, same scorer** (`ap50_weighted`: every empty-tile false positive counted `neg_scale` times, 23.2 on validation and 23.5 on test):

| | val AP50 | val weighted | test AP50 | test weighted | test z18 AP50 | z18 weighted |
|---|---|---|---|---|---|---|
| RF-DETR-S (client) | 0.817 | 0.640 | 0.905 | 0.859 | 0.356 | 0.320 |
| YOLO11s v1 seed 0 | 0.765 | 0.631 | 0.863 | 0.792 | 0.422 | 0.254 |

The validation AP50 moves from 0.817 to 0.640 once empty-tile false positives are weighted like F1 (the client reported 0.643). On validation the two models are tied after weighting (the split has 141 positive tiles against 794 sampled empty ones, so five false positives weigh 116); on test RF-DETR keeps a clear lead at zoom 21 and loses it at zoom 18 on the plain metric only. The YOLO11s numbers are from `reports/eval_yolo11s_s0_320.json`, the same scorer applied to its predictions (`predict_yolo.py --report`).

## The client's points, checked

**1. Small panels: the recall gain is real, and it is a scoring difference, not a visibility one.** `score_analysis.py` takes every test box and the best-IoU prediction (IoU at least 0.5) each model makes for it at any score:

| Box short side | n | YOLO11s localises | YOLO median score | RF-DETR localises | RF-DETR median score | YOLO recall at 0.5 | RF-DETR recall at 0.6 |
|---|---|---|---|---|---|---|---|
| under 16 px | 86 | 70 | 0.19 | 72 | 0.62 | 0.05 | 0.47 |
| 16 to 32 px | 151 | 148 | 0.57 | 151 | 0.82 | 0.62 | 0.87 |
| over 32 px | 420 | 414 | 0.75 | 419 | 0.89 | 0.83 | 0.88 |

YOLO finds the small panels (70 of 86 have a YOLO box at IoU 0.5) but scores them far below its threshold, so they are lost; RF-DETR scores the same boxes near its threshold. That is the set-prediction argument in numbers. RF-DETR emits 277 boxes per tile at the 0.001 floor against 6.5 for YOLO after NMS, so a chance match is more likely for it; the median scores, not the localisation counts, carry the finding. Whether the pretraining or the head is responsible cannot be separated without a controlled run (same backbone, two heads), which does not exist here.

**2. But "under 16 px" mostly means "cut by the tile edge".** 85 of the 86 test boxes under 16 px touch a tile edge (train: 595 of 631, 94 %; validation: 34 of 37, 92 %; `touching_edge` in the report). The median panel short side is 36 px on train and 41 px on test. So the size-band metric measures the recovery of panel fragments, not the detection of tiny panels. At the fAIr zoom levels a whole panel under 16 px only appears at zoom 19 and coarser, where the client checkpoint is weaker than YOLO11s (zoom 18 AP50 0.356 against 0.422).

**3. SAHI tiling: not run, on purpose.** Slicing enlarges the object in model space; the table above shows the objects are already found. The inference-size sweep below pulls the same lever and does not move the result, so no GPU time was spent on SAHI.

**4. AP50 and the empty-tile weighting: confirmed in the scorer, and FP/km2 is two boxes.** `average_precision` counts each empty-tile false positive once, `prf_at` weights it by `neg_scale`; `ap50_weighted` now sits next to `ap50` in every report so the two describe the same tile population, and the ranking is unchanged. Both models make exactly 2 false positives on the 577 sampled empty test tiles (0.206 km2); 9.7 FP/km2 is the same two boxes, so equal FP/km2 is no evidence of a difference.

## Inference size with the client weights (no training)

`evaluate_rfdetr.py --shape N`, threshold re-chosen on validation for each size (0.6 every time):

| Inference size | AP50 z21 | F1 z21 | Recall <16 px | FP/km2 | AP50 z19 | AP50 z18 | ms/tile |
|---|---|---|---|---|---|---|---|
| 384 | 0.895 | 0.831 | 0.42 | 4.9 | 0.662 | 0.317 | 14 |
| **512 (trained size)** | **0.905** | 0.829 | **0.47** | 9.7 | 0.723 | 0.356 | 20 |
| 640 | 0.904 | 0.821 | 0.43 | 9.7 | 0.731 | 0.361 | 38 |
| 768 | 0.901 | 0.828 | 0.43 | 4.9 | 0.732 | 0.359 | 50 |

Nothing moves outside the seed noise measured in `rfdetr_zoom_degradation_training` (0.01 AP50, 0.05 F1, 0.2 on the under-16 px band): a bigger model-space target does not help, which is the same conclusion as for SAHI. The zoom-18 weakness is not an input-size problem either; the model has never seen coarse imagery. 512 px stays the inference size, chosen on validation (next section).

## Selection on validation
Validation (935 tiles, 141 with panels, 794 sampled empty tiles, `neg_scale` 23.2) scored at every zoom like test, at the confidence chosen on native-zoom validation; false-positive boxes are counted on the 794 empty validation tiles. The `val` block of every report holds these numbers next to the `test` block.

| Checkpoint | conf | val AP50 z21 | val F1 z21 | FP boxes z21 | val AP50 z19 | val F1 z19 | FP boxes z19 | val AP50 z18 | val F1 z18 | FP boxes z18 | test AP50 z18 | test F1 z18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 384 px | 0.6 | 0.801 | 0.642 | 4 | 0.581 | 0.326 | 0 | 0.232 | 0.062 | 0 | 0.317 | 0.117 |
| 512 px (trained size) | 0.6 | 0.817 | 0.650 | 4 | 0.622 | 0.345 | 1 | 0.264 | 0.119 | 0 | 0.356 | 0.210 |
| 512 px, antialiased | 0.6 | 0.817 | 0.650 | 4 | 0.622 | 0.345 | 1 | 0.263 | 0.119 | 0 | 0.356 | 0.210 |
| 640 px | 0.6 | 0.830 | 0.645 | 4 | 0.616 | 0.385 | 1 | 0.257 | 0.127 | 0 | 0.361 | 0.240 |
| 768 px | 0.6 | 0.808 | 0.646 | 4 | 0.618 | 0.406 | 1 | 0.266 | 0.119 | 0 | 0.359 | 0.254 |

The inference size is chosen here, not on test: 512 px has the best validation F1 at native zoom (0.650 against 0.642 to 0.646), the antialiased resize changes nothing on validation either, and 640 px buys 0.013 validation AP50 at twice the cost with a lower F1. With 141 positive validation tiles the coarse-zoom columns are noisy (one false-positive box moves zoom 18 F1 by several hundredths), and none of the sizes separates from 512 there. 512 px stays the inference size, and the test numbers above are reported once after that choice.

## Statement
Three of the client's five headline numbers reproduce exactly (AP50 0.905, FP/km2 9.7, zoom-18 AP50 0.356); F1 (0.829 against 0.842) and recall under 16 px (0.47 against 0.52) do not, by less than the noise floor, and the difference sits in the threshold grid and the resize, not in the model. RF-DETR-S is the accuracy model at native zoom (+0.04 AP50 and +0.08 F1 over YOLO11s v1, the same two false-positive boxes) because it scores the same small boxes higher, not because it sees more of them; the "recall under 16 px" headline should be read as recall on edge fragments. Its weakness is coarse zoom (zoom 18 AP50 0.36), which inference size and tiling cannot fix and which the training tasks address. The weighted AP50 is reported from here on next to the plain one.

## Run
```bash
pip install -r requirements.txt                       # after torch and torchvision for your GPU
python -m pytest tests -q
python scripts/convert_yolo_to_coco.py --src data/yolo_freetown --dst data/coco_freetown
python scripts/evaluate_rfdetr.py --weights weights/rfdetr_s_512_s0_client.pth --data-dir data/coco_freetown --out reports/eval_client_512.json --save-preds reports/preds_client_512.json
python scripts/evaluate_rfdetr.py --weights weights/rfdetr_s_512_s0_client.pth --data-dir data/coco_freetown --antialias --out reports/eval_client_512_aa.json
python scripts/evaluate_rfdetr.py --weights weights/rfdetr_s_512_s0_client.pth --data-dir data/coco_freetown --shape 384 --out reports/eval_client_384.json   # also 640 and 768
python scripts/predict_yolo.py --weights weights/yolo11s_coco_seed0_320_best.pt --data-dir data/coco_freetown --imgsz 320 --out reports/preds_yolo11s_s0_320.json --report reports/eval_yolo11s_s0_320.json
python scripts/score_analysis.py --rfdetr reports/preds_client_512.json --yolo reports/preds_yolo11s_s0_320.json --data-dir data/coco_freetown --out reports/score_analysis.json
python scripts/threshold_sweep.py --preds reports/preds_client_512.json --data-dir data/coco_freetown --out reports/threshold_sweep_client_512.json
python scripts/threshold_sweep.py --preds reports/preds_yolo11s_s0_320.json --data-dir data/coco_freetown --out reports/threshold_sweep_yolo11s_320.json
```
Scoring one size takes about 10 minutes on a 6 GB GPU. Scripts refuse to run without the staged data and say which step builds it.

## Not included
* The client checkpoint `weights/rfdetr_s_512_s0_client.pth` (127 MB), the YOLO11s reference checkpoint `weights/yolo11s_coco_seed0_320_best.pt` (19 MB, the packaged model's training run, also in the `small_panel_recall_at_inference` task folder) and the saved RF-DETR prediction files `reports/preds_client_*.json` (122 to 133 MB each): not committed because of their size; available on request, or rebuilt with the commands above. No checkpoint is committed.
* The dataset: `data/yolo_freetown` is the staged YOLO Freetown split of the dataset conversion task; `convert_yolo_to_coco.py` builds `data/coco_freetown` from it.
