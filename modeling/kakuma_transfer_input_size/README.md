# Solar Panels: Kakuma transfer test and input-size check

## What is here
| Path | Content |
|---|---|
| `scripts/kakuma_test.py` | Runs the fine-tuned weights on Kakuma at several tile sizes; scores raw labels and labels merged at 0, 0.5, 1 and 2 m |
| `scripts/visualize_predictions.py` | Draws detections with confidence scores on tiles of each dataset |
| `solar_panels/` | Dataset readers and the scoring helpers the scripts import |
| `solar_modeling/` | Metrics, splits, geo helpers |
| `results/results.json` | Kakuma scores per tile size, merge radius and input size |
| `viz/*.png` | Prediction pictures per dataset: solid red = correct box (with its confidence), orange = false alarm, dashed pink = weak box, dashed blue = missed label |

## Findings
* Merging neighbouring Kakuma panels helps only mildly at 0.5 m.
* The main Kakuma gap is recall on small panels, not label style.
* Input size at inference: 320 px is best on Kakuma (AP50 0.618 and F1 0.422 with 0.5 m merge). 416 px raises AP50 only for unmerged labels (0.591 against 0.546) and gives lower recall and F1 (0.388). Training at a larger input is compared in the seeds and input-size trial.

## Run
```bash
python scripts/kakuma_test.py --weights <best.pt> --sizes 320 416 --conf 0.5      # needs data/raw/kakuma
python scripts/visualize_predictions.py --onnx <model.onnx> --out viz              # needs the solar-hot library on PYTHONPATH and the eval tiles
```
