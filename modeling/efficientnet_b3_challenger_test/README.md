# EfficientNet-B3 challenger test

Question: does an EfficientNet backbone with a Faster R-CNN detection head beat YOLO11s on the Freetown benchmark, under the same protocol?

Model: torchvision Faster R-CNN, EfficientNet-B3 backbone (ImageNet weights) with an FPN of 128 channels (four backbone levels plus a pooled level), 18.4 M parameters, 320 px input, anchors 16 to 384 px. Training: 20 epochs on the Freetown train split, batch 8, AdamW lr 2e-4 with weight decay 1e-4, one-cycle cosine schedule (5% warm-up), gradient clipping at 10, mixed precision, horizontal and vertical flips and brightness jitter (0.8 to 1.2), seed 0, one run. The checkpoint of the best validation epoch (epoch 15, validation AP50 0.798) is scored. Scoring follows `EVALUATION_PROTOCOL.md`: the confidence is chosen on validation, validation and test are scored at zoom 21 to 18, and test is read at that confidence. The first run scored on a confidence grid that stopped at 0.70, which turned out to be the grid edge; the grid was then extended to 0.98 and the first test reading is kept as the second report.

## What is here
| Path | Content |
|---|---|
| `scripts/effnet_detector.py` | The detector: training, the scoring used for every report (`score_checkpoint`), checks of the tile counts against `manifest.json` |
| `scripts/effnet_rescore.py` | Scores a saved checkpoint with the wide or the original confidence grid |
| `reports/eval_effnet_b3_frcnn_widegrid.json` | Final report: confidence 0.93 chosen on validation (grid up to 0.98), `val` and `test` per zoom |
| `reports/eval_effnet_b3_frcnn.json` | Same checkpoint with the first grid that stopped at 0.70 (confidence 0.70, the edge of that grid) |
| `reports/eval_yolo11s_reference.json` | YOLO11s at 320 px, seed 0, same benchmark and scoring |
| `results/history.json`, `effnet_b3.log` | Loss and validation AP50 per epoch of the training run |
| `tests/` | Plumbing tests (scoring rules, one-epoch run on synthetic tiles, clear messages without data) |
| `weights/` | Place `effnet_b3_frcnn_best.pt` here (74 MB, not in the repository; SHA-256 `912c8fb573090cc4919f2b9654b09b950fe7ffd2345064c1340d569a7406d9ee`) |

## Results on the Freetown test split (one seed)
Confidence 0.93, chosen on validation.

| Zoom | AP50 | P | R | F1 |
|---|---|---|---|---|
| 21 | 0.887 | 0.68 | 0.87 | 0.762 |
| 20 | 0.849 | 0.74 | 0.81 | 0.773 |
| 19 | 0.702 | 0.89 | 0.59 | 0.706 |
| 18 | 0.266 | 0.65 | 0.14 | 0.226 |

At zoom 21, recall on panels under 16 px is 0.49 (86 boxes) and the false-box rate on empty tiles is 38.8 per km2. With the first grid (confidence 0.70) the same checkpoint gives P 0.55, R 0.90, F1 0.681 and 77.6 false boxes per km2; AP50 does not depend on the confidence and is the same.

## Comparison with YOLO11s (320 px, three seeds)
YOLO11s values are the range over seeds 0 to 2 of the seeds-and-input-size study; EfficientNet-B3 is one run. Both are best-epoch checkpoints selected on validation (EfficientNet-B3: epoch 15 of 20, validation AP50 0.798, median over epochs 0.773), so validation values are optimistic for both. A difference counts only when it lies outside the YOLO11s seed range (protocol rule 6); with one EfficientNet seed this is a one-sided check.

| | EfficientNet-B3 | YOLO11s |
|---|---|---|
| Validation AP50, zoom 21 | 0.798 | 0.765 to 0.773 |
| Validation F1, zoom 21 | 0.627 | 0.669 to 0.686 |
| Test AP50, zoom 21 | 0.887 | 0.832 to 0.864 |
| Test F1, zoom 21 | 0.762 | 0.715 to 0.745 |
| Test recall under 16 px | 0.49 | 0.02 to 0.05 |
| Test false boxes per km2 | 38.8 | 9.7 to 14.6 |
| Test AP50, zoom 18 | 0.266 | 0.363 to 0.422 |

* **AP50:** EfficientNet-B3 is above the YOLO11s seed range on both splits (validation 0.798 against 0.765 to 0.773, test 0.887 against 0.832 to 0.864).
* **F1:** above the range on test (0.762 against 0.715 to 0.745) and below it on validation (0.627 against 0.669 to 0.686). The F1 depends on the precision at the chosen confidence, which is lower on validation (0.52) than on test (0.68).
* **Small panels and false boxes:** recall under 16 px is 0.49 against 0.02 to 0.05, at 2.7 to 4 times the false boxes per km2 (38.8 against 9.7 to 14.6), and zoom 18 AP50 is lower (0.266 against 0.363 to 0.422).
* **Validation below test:** validation AP50 is below test AP50 for every model in the reports (YOLO11s 0.765 to 0.773 against 0.832 to 0.864). The two splits differ (141 panel tiles and 220 boxes on validation against 383 and 657 on test, and a larger share of boxes under 16 px on validation, 17% against 13%); the cause of the gap was not isolated.

## Statement
Promising on accuracy, one seed, not yet exported to ONNX. EfficientNet-B3 is ahead of YOLO11s on AP50 on both splits, on test F1 and on small-panel recall, but its validation F1 is below YOLO11s, it produces 2.7 to 4 times the false boxes and has a weaker zoom 18. One EfficientNet seed cannot show that the lead is more than seed spread, so the claim stays promising and unconfirmed until three seeds are run.

## Run
```bash
pip install -r requirements.txt                       # after torch and torchvision for your GPU
python -m pytest tests -q
python scripts/effnet_detector.py --backbone b3 --epochs 20 --batch 8 --name effnet_b3_frcnn   # needs data/yolo_freetown; --batch 8 on a 6 GB GPU
python scripts/effnet_rescore.py --weights weights/effnet_b3_frcnn_best.pt --grid wide          # rewrites the two reports from a saved checkpoint
python scripts/effnet_rescore.py --weights weights/effnet_b3_frcnn_best.pt --grid original
```
The Freetown dataset (`data/yolo_freetown` with `images`, `labels` and `manifest.json`) is built by the conversion scripts of the other task folders. The ImageNet weights are downloaded by torchvision on first use. The reported run took 22 hours because the GPU was shared with other jobs and epochs lasted 70 to 100 minutes instead of about 6. Training writes `runs/<name>/best.pt` and `reports/eval_<name>_widegrid.json`; the reports here were produced with `effnet_rescore.py` from the saved checkpoint, and their test numbers equal the ones of the original run.
