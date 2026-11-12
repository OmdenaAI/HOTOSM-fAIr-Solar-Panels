# Solar Panels: Initialisation ablation and base model choice

## What is here
| Path | Content |
|---|---|
| `configs/init_ablation.yaml`, `configs/yolo11s_baseline.yaml` | Ablation arms and the shared recipe |
| `scripts/run_init_ablation.py`, `train_yolo.py`, `evaluate_yolo.py` | Training and scoring |
| `solar_modeling/` | Metrics, splits, geo helpers |
| `tests/` | 17 tests; the one that checks the eadx weights file skips when it is not downloaded |
| `results/eval_abl_*.json`, `results/runs/*` | Test reports, `args.yaml`, per-epoch `results.csv`, curves |
| `weights/yolo11s_coco_start_best.pt` | Best YOLO11s (COCO start) weights |
| `EVALUATION_PROTOCOL.md` | Scoring rules |

## Results (Freetown test, one seed)
| Run | AP50 z21 | P | R | F1 | AP50 z19 | AP50 z18 |
|---|---|---|---|---|---|---|
| YOLO11s, COCO start | 0.864 | 0.83 | 0.67 | 0.744 | 0.697 | 0.422 |
| YOLO26-L, COCO start | 0.860 | 0.73 | 0.77 | 0.753 | 0.681 | 0.245 |
| YOLO26-L, eadx solar start | 0.826 | 0.81 | 0.61 | 0.700 | 0.698 | 0.374 |

Decision: YOLO11s from COCO is the base model (same accuracy as YOLO26-L at a third of the size; the solar start is worse).

## Run
```bash
pip install -r requirements.txt
python scripts/run_init_ablation.py --dry-run     # prints the commands; drop --dry-run to train (needs data/yolo_freetown, the converted Freetown dataset)
python -m pytest tests -q
```
