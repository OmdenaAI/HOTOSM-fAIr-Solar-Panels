#!/usr/bin/env bash
# The four online-degradation runs of this task, each scored right after training. Needs data/coco_freetown
# (convert_yolo_to_coco.py). One job at a time on a 6 GB GPU: never score beside a training run.
cd "$(dirname "$0")/.."
run() {  # name model [train args...]
  NAME=$1; MODEL=$2; shift 2
  python scripts/train_rfdetr.py --data-dir data/coco_freetown --run "$NAME" --model "$MODEL" \
     --online-degrade 0.5 --epochs 40 --patience 10 --ema-early-stop --scheduler cosine "$@"
  python scripts/evaluate_rfdetr.py --model "$MODEL" --weights "runs/$NAME/checkpoint_best_total.pth" --data-dir data/coco_freetown \
     --out "reports/eval_$NAME.json" --save-preds "reports/preds_$NAME.json"
}
# corrected Downscale factors (0.25 / 0.125 / 0.0625 of the resized tile = z20 / z19 / z18 of a 256 px source), the default
run rfdetr_s_512_online40_fix small
run rfdetr_n_384_online40_fix nano
# the first pair, kept as the record of the factor mistake: it used one Downscale with a continuous range 0.125 to 0.5
# (z20 to z19 at most, see runs/<run>/train_config_requested.json); the closest the trainer draws today is this
run rfdetr_s_512_online40 small --online-degrade-scales 0.125,0.25,0.5
run rfdetr_n_384_online40 nano  --online-degrade-scales 0.125,0.25,0.5
