# Evaluation protocol: YOLO11s detection first

Built from HOT's guidance (Kshitij Sharma, 7 Oct biweekly meeting), the team's Solar plan (5 Oct, acceptance criteria) and what the HOT dataset allows. Where the guidance is unclear, this file says so.

## 1. What Kshitij said, and what we do about it

| # | Kshitij's point (paraphrased) | Protocol item |
|---|---|---|
| 1 | Pick a benchmark dataset and never expose it to training or to any architecture. "Very clear, standard practice." | The Freetown `test` split of `hotosm/fAIr-guru-td-solar` is frozen. The confidence threshold is chosen on `validation`; test is scored once per model. No hyperparameter, threshold or architecture decision uses test. |
| 2 | HOT will provide a test dataset; "you don't need to build it." | The HF dataset is the one now available from HOT. HOT is still to confirm it is that dataset. |
| 3 | Hand-label at least 100 tiles from OAM per use case, in an area the model has never seen. Fine-tune on 100, validate on 20, test on 30. Spend two or three days on it. | Adaptation arm: 150 tiles from an unseen area, split by spatial block with `solar_modeling/splits.py` (`split_blocks`, counts 100/20/30). The base model never sees that area. |
| 4 | Pick the winner by how well the model transfers to the small labelled set, not only by accuracy; "accuracy also matters." Tune hyperparameters on the validation tiles. | Primary ranking: F1 and AP50 on the 30 adaptation test tiles after fine-tuning on 100. Secondary: fixed-benchmark accuracy. |
| 5 | Use a low learning rate; solar has lots of background, so handle the imbalance. | Fine-tune regime: `lr0=0.001`, partial freeze (`configs/yolo11s_baseline.yaml`). The guidance names the imbalance tool unclearly (it reads like "DK", probably a Dice-type loss); YOLO has no such switch, so we handle it with a fixed negative:positive tile ratio and by reporting false positives per km². |
| 6 | Don't chase "beats the COCO baseline" for its own sake. What matters is that the model does not lose what it learned (forgetting) and does not overfit. | COCO-start YOLO11s is kept as a **diagnostic**, not a goal. Forgetting is measured directly: score the base weights and the fine-tuned weights on the same fixed benchmark and report the change (`metrics.forgetting`, `evaluate_yolo.py --compare`). He also says beating COCO is a useful signal of forgetting, so we report it. |
| 7 | "Unseen region with 10% of the data … frame it better … fix the data set there." | Sample-efficiency curve with nested subsets of the adaptation training tiles (10%, 25%, 100%, one fixed permutation: `nested_fractions`), so the sets don't change between models. |
| 8 | Large ResNet-style models overfit 100 tiles unless carefully tuned. | YOLO11s is small (9.4 M parameters). We log the train-vs-validation gap, use early stopping, and report seed range. |
| 9 | Compare backbones by swapping them; don't run more self-supervised pretraining. | Later arm. Not part of the YOLO baseline. |
| 10 | Focus time on literature, benchmark and test-set creation, and on measuring transfer. | This file and the splits are the benchmark; the writeup carries the citations. |

## 2. Team criteria from the Solar plan that we keep

- Metrics: precision, recall, F1 at IoU 0.5; AP50 (and AP50-95 when Ultralytics reports it); false-positive rate on a look-alike set (skylights, glass and metal roofs, solar water heaters); object-level F1 on final polygons (polymetrics) at packaging time.
- Reporting per GSD band and per region.
- ONNX versus PyTorch parity on a fixed set of real chips (packaging phase).
- COCO-start comparison at 10%, 25% and 100% of the target training tiles (kept as the diagnostic in row 6).

## 3. Rules for every run

1. **Threshold on validation only.** `best_f1_conf` is fitted on `validation` at native zoom and applied unchanged to `test` and to every degraded zoom.
2. **Natural prevalence.** Only about 1–3% of the dataset's tiles contain solar. Evaluation keeps a sample of the empty tiles, so precision uses `neg_scale = real empty tiles / sampled empty tiles` from the manifest. Raw and scaled numbers are both stored.
3. **Zoom bands.** Tiles are z21 (nominal 7.4 cm). z20, z19 and z18 are produced by downsampling by 2, 4 and 8 and resizing back to 256 px. z18 is the coarsest zoom HOT accepts, so it's the hard case. This simulates coarser imagery; it does not replace real multi-zoom data.
4. **Size bands.** Recall by box short side in pixels at native zoom: under 16, 16–32, over 32.
5. **False positives per km².** Counted on empty tiles with the nominal tile ground size (18.9 m at z21, Freetown latitude).
6. **Seeds.** Three seeds per configuration. Differences inside the seed range are ties.
7. **Label conversion.** Float pixel bounds; boxes thinner than 3 px dropped (`--min-side`); both are recorded in `manifest.json`.
8. **No smoke-run numbers.** A few sample tiles split by tile index serve the plumbing tests only; nothing scored on them is reported.
9. **Selection on validation.** Model, recipe and input-size choices are made on the validation block of each report (`val`, scored at every zoom like test). The test block is reported once per run, after the choice.

## 3b. IoU is fragile for small boxes (team note, 20 Oct)

A teammate noted that a one or two pixel shift drops IoU to about 84%. For a box of width w and a shift of s pixels, IoU = (w - s) / (w + s):

| Box width | 1 px shift | 2 px shift | Where this width occurs |
|---:|---:|---:|---|
| 12 px | 0.85 | 0.71 | Bradbury median at 30 cm (z19) |
| 11 px | 0.83 | 0.69 | |
| 6 px | 0.71 | 0.50 | rooftop array at z18 (0.6 m) |
| 30 px | 0.94 | 0.88 | same array at z21 (7.4 cm) |

So IoU 0.5 is already strict at z18, and OSM labels carry their own 1–2 px errors. Report AP50 as the headline, add IoU 0.3 and a centre-distance match for z19 and z18, and never compare IoU-based scores across zooms without saying so. This is our reading of the remark, still to be confirmed with HOT.

## 3c. Initialisation ablation

Same protocol, three arms that differ only in starting weights (COCO YOLO26-L, solar-trained YOLO26-L from eadx, COCO YOLO11s). Zero-shot scores of the eadx weights on our datasets (no training) are reported in the solar-pretrained weights trial; they are the floor to beat.

## 3d. Detector trials on the COCO layout (RF-DETR, DEIM)

The RF-DETR and DEIM trainers read the Roboflow COCO layout, so `scripts/convert_yolo_to_coco.py` rewrites the staged YOLO Freetown split into `train`, `valid` and `test` folders with one `_annotations.coco.json` each: the same tiles, the same sampled empty tiles (kept as images without annotations) and the same `manifest.json`, checked against the manifest counts at conversion. Scoring is unchanged: `scripts/evaluate_rfdetr.py` (and `evaluate_deim.py`) apply rules 1 to 5 and 9 with the same `solar_modeling/metrics.py` as the YOLO trials, keep predictions down to confidence 0.001 for AP50, choose the threshold on the native-zoom validation split from the grid in `configs/eval.yaml`, and report `ap50_weighted` next to `ap50`: the same precision-recall curve with every empty-tile false positive counted `neg_scale` times, so AP50 and F1 describe the same population of tiles. Inference runs at the checkpoint's training size unless the report says otherwise. Before anything is scored, the scorer checks the tile, positive-tile and box counts of each split against `manifest.json` and the image files on disk and stops on a mismatch (the counts are the `splits` block of every report); and it scores the validation split at every zoom like test (the `val` block, rule 9), so the inference size, the recipe and the candidate are chosen on validation and the test block is reported once.

## 4. Limits of this protocol

- **One city, one scene.** The HF dataset is Freetown only (one OAM scene, z21, solar only). Its `test` split is spatially separated from `train`, so it's a fair within-scene benchmark. It says nothing about transfer to a new region. The adaptation arm needs a different area, which we don't have labelled yet.
- **Loose boxes.** In a 64-box sample of the labels, the median polygon fills only 50% of its axis-aligned box, and 23% of boxes overlap another at IoU above 0.3. Axis-aligned detection of rotated rooftop arrays is therefore a lossy target; expect NMS trouble and a ceiling on box IoU. YOLO11s-OBB or segmentation is the follow-up arm.
- **OSM labels.** The labels were mapped by volunteers in Tasking Manager; omissions look like false positives. Report the false-positive rate with that caveat.
- **Rights.** The dataset lists cc-by-4.0 and odbl without saying which covers what. HOT supplied it and is to confirm which applies.
