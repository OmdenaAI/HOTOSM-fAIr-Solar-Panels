#!/usr/bin/env bash
# The five runs of this task in order, each scored right after training. Needs data/coco_freetown (convert_yolo_to_coco.py),
# data/coco_freetown_zoomft, data/coco_freetown_zoomaug and data/coco_freetown_hardneg (build_zoom_aug.py, see the README)
# and the client checkpoint in weights/. One job at a time on a 6 GB GPU: never score beside a training run.
cd "$(dirname "$0")/.."
score() {  # run-name report-name
  python scripts/evaluate_rfdetr.py --weights "runs/$1/checkpoint_best_total.pth" --data-dir data/coco_freetown \
     --out "reports/eval_$2.json" --save-preds "reports/preds_$2.json"
}
# 1. zoom-degradation fine-tune of the client checkpoint (4 epochs, lr 2e-5, every epoch kept, best by validation mAP)
python scripts/train_rfdetr.py --data-dir data/coco_freetown_zoomft --run zoomft_from_client \
   --init weights/rfdetr_s_512_s0_client.pth --epochs 4 --lr 2e-5 --no-early-stop
score zoomft_from_client zoomft_from_client_512
# 2. the client recipe from the COCO base on the native set (seed control) and on the zoom-augmented set
python scripts/train_rfdetr.py --data-dir data/coco_freetown        --run rfdetr_s_512_s0_local
score rfdetr_s_512_s0_local rfdetr_s_512_s0_local
python scripts/train_rfdetr.py --data-dir data/coco_freetown_zoomaug --run rfdetr_s_512_zoomaug
score rfdetr_s_512_zoomaug rfdetr_s_512_zoomaug
# 3. hard-negative fine-tune of the candidate, seeds 0 and 1 (2 epochs, lr 2e-5)
python scripts/train_rfdetr.py --data-dir data/coco_freetown_hardneg --run zoomft_hardneg \
   --init runs/zoomft_from_client/checkpoint_best_total.pth --epochs 2 --lr 2e-5 --no-early-stop
score zoomft_hardneg zoomft_hardneg
python scripts/train_rfdetr.py --data-dir data/coco_freetown_hardneg --run zoomft_hardneg_s1 \
   --init runs/zoomft_from_client/checkpoint_best_total.pth --epochs 2 --lr 2e-5 --no-early-stop --seed 1
score zoomft_hardneg_s1 zoomft_hardneg_s1
