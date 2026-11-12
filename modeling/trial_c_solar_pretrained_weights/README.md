# Trial C: solar-pretrained weights

Question: do weights already trained on solar panels beat generic COCO weights, first used as they are (zero-shot) and then as the starting point for fine-tuning on Freetown?

Weights tested: eadx YOLO26-L fine-tuned on IGN BD ORTHO imagery at 0.2 m (Hugging Face `eadx/solar-panels-IGN-bdortho`, MIT) and the Zenodo YOLO11n oriented-box panel detector. See `zero_shot/weights_info/weights_listing.txt`.

## What is here
| Path | Content |
|---|---|
| `zero_shot/notebooks/External_weights_comparison.ipynb` | Every external weight on every dataset without training |
| `zero_shot/notebooks/Before_after_weights_comparison.ipynb` | The same weights before and after Freetown fine-tuning, against the COCO-start models |
| `zero_shot/scripts/run_external_inference.py` | Incremental inference per dataset; `hf_inspect.py` reads the weight metadata |
| `zero_shot/solar_panels/` | Dataset readers (Freetown test, Kakuma, PV01, PV03, BDAPPV, Queens, Bradbury, PV4GER), `detection_eval.py`, download helpers |
| `zero_shot/solar_modeling/` | Metrics the scoring helpers import |
| `zero_shot/weights_info/weights_listing.txt` | Which weight files the scripts expect under `zero_shot/weights/` (not copied) |
| `zero_shot/results/` | `metrics_table.csv`, `before_after_metrics.csv`, PR curves, heatmaps, prediction overlays, `gt.json` |
| `finetune_start/configs/init_ablation.yaml` | The three fine-tuning arms: YOLO26-L from eadx weights, YOLO26-L from COCO, YOLO11s from COCO, same data and recipe |
| `finetune_start/scripts/` | `run_init_ablation.py`, `train_yolo.py`, `evaluate_yolo.py` |
| `finetune_start/results/eval_abl_*.json`, `results/runs/*` | Test reports, `args.yaml`, per-epoch `results.csv`, curves |
| `finetune_start/tests/` | 17 tests (one skips until the eadx weights are downloaded) |
| `finetune_start/EVALUATION_PROTOCOL.md` | Scoring rules |

## 1. Zero-shot (no training), AP50 / F1 per dataset
| Dataset | Labels | eadx native | eadx at 0.20 m | Zenodo OBB |
|---|---|---|---|---|
| oam_freetown_test | 329 | 0.093 / 0.143 | 0.154 / 0.165 | 0.000 / 0.000 |
| kakuma | 304 | 0.162 / 0.285 | 0.023 / 0.020 | 0.000 / 0.005 |
| bradbury | 202 | 0.328 / 0.434 | 0.258 / 0.388 | 0.000 / 0.000 |
| queens | 152 | 0.073 / 0.127 | 0.203 / 0.200 | 0.000 / 0.000 |
| pv4ger | 521 | 0.004 / 0.004 | 0.156 / 0.188 | 0.000 / 0.003 |
| bdappv | 97 | 0.352 / 0.388 | 0.100 / 0.079 | 0.000 / 0.000 |
| pv01 | 55 | 0.015 / 0.000 | 0.142 / 0.136 | 0.000 / 0.000 |
| pv03 | 25 | 0.350 / 0.489 | 0.003 / 0.025 | 0.000 / 0.000 |

Best case on Freetown test is AP50 0.154 (eadx, imagery resampled to 0.20 m). No external weight is usable as it is.

## 2. As the starting point for fine-tuning on Freetown (test split, zoom 21, 320 px, seed 0)
| Start weights | Model | AP50 | P | R | F1 | AP50 z19 | AP50 z18 |
|---|---|---|---|---|---|---|---|
| eadx solar | YOLO26-L | 0.826 | 0.81 | 0.61 | 0.700 | 0.698 | 0.374 |
| COCO | YOLO26-L | 0.860 | 0.73 | 0.77 | 0.753 | 0.681 | 0.245 |
| COCO | YOLO11s | 0.864 | 0.83 | 0.67 | 0.744 | 0.697 | 0.422 |

Best Ultralytics validation mAP50 of the eadx start: 0.801 at epoch 31, the same as the COCO start.

AP50 on every dataset, before and after fine-tuning (notebook scoring on the fixed evaluation tiles; the Freetown number differs from the protocol number above because the tile sample differs):

| Dataset | eadx zero-shot | eadx, fine-tuned | COCO YOLO26-L, fine-tuned | COCO YOLO11s, fine-tuned |
|---|---|---|---|---|
| oam_freetown_test | 0.093 | 0.858 | 0.869 | 0.877 |
| kakuma | 0.162 | 0.494 | 0.524 | 0.506 |
| queens | 0.073 | 0.458 | 0.427 | 0.465 |
| pv4ger | 0.004 | 0.522 | 0.550 | 0.575 |
| pv01 | 0.015 | 0.808 | 0.824 | 0.805 |
| bradbury | 0.328 | 0.110 | 0.133 | 0.171 |
| bdappv | 0.352 | 0.180 | 0.104 | 0.166 |
| pv03 | 0.350 | 0.008 | 0.015 | 0.053 |

## Conclusion
* Zero-shot, none of the published solar weights works on our imagery.
* As a starting point, the eadx solar weights are worse than COCO on the Freetown test split (AP50 0.826 against 0.860, recall 0.61 against 0.77) and on 16 to 32 px panels. Solar features learned on 0.2 m French imagery do not transfer to 7.4 cm Freetown tiles better than generic COCO features.
* Rejected. The base model starts from COCO weights (YOLO11s).

## Run
```bash
cd zero_shot && pip install -r requirements.txt
python scripts/run_external_inference.py            # needs data/raw/<dataset> and the weights listed in weights_info/
cd ../finetune_start && pip install -r requirements.txt
python scripts/run_init_ablation.py --dry-run       # drop --dry-run to train; needs data/yolo_freetown
python -m pytest tests -q
```
