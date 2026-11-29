#!/usr/bin/env bash
# DEIM-D-FINE-S end to end, run from the task folder with the DEIM environment active (see the README):
#   bash deim/run_deim.sh
# 1. smoke test (deim/configs/smoke.yml, 64 tiles, 2 epochs) so a config error fails in minutes, not hours,
# 2. the 16-epoch run from the COCO checkpoint,
# 3. protocol scoring (best_stg2.pth if the no-augmentation stage improved, else best_stg1.pth),
# 4. CPU latency of the new checkpoint and of the client RF-DETR-S (nothing else running on the machine).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
CFG=deim/configs/deim_dfine_s_512_freetown_16ep.yml
INIT=deim/weights/deim_dfine_s_coco.pth
RUN=deim/runs/deim_dfine_s_512

python deim/make_smoke_subsets.py
python deim/DEIM/train.py -c deim/configs/smoke.yml -t "$INIT" --seed 0 -d cuda --use-amp --output-dir deim/runs/smoke || exit 1
python deim/DEIM/train.py -c "$CFG" -t "$INIT" --seed 0 -d cuda --use-amp || exit 1

BEST=$RUN/best_stg2.pth; [ -f "$BEST" ] || BEST=$RUN/best_stg1.pth
python scripts/evaluate_deim.py --weights "$BEST" --config "$CFG" --data-dir data/coco_freetown \
   --out reports/eval_deim_dfine_s_512.json --save-preds reports/preds_deim_dfine_s_512.json
python scripts/cpu_latency.py --model deim   --name "DEIM-D-FINE-S 512"      --weights "$BEST" --config "$CFG"
python scripts/cpu_latency.py --model rfdetr --name "RF-DETR-S 512 (client)" --weights weights/rfdetr_s_512_s0_client.pth
