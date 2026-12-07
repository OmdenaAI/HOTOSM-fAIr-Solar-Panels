#!/usr/bin/env bash
# Transfer of the Freetown-trained RF-DETR candidates to an unseen area (Kakuma and Kalobeyei camps), on the three
# adaptation splits of the few-tile adaptation task (about 150 train / 45 validation / 60 test tiles of 256 px at
# 4.97 cm/px, panels merged at 0.5 m; built there by scripts/build_kakuma_adaptation_sets.py). Per split: zero-shot
# scoring of the client S, the hard-negative S and the N 384 checkpoints (threshold chosen on the split's validation
# tiles), a 10-epoch fine-tune of the two candidates on the split's train tiles at lr 2e-5, and a COCO-start run of S
# with the client recipe as the "no Freetown pretraining" reference. One job at a time on a 6 GB GPU.
set -euo pipefail  # a failed training or scoring stops the chain instead of leaving a start "missing" in the summary
cd "$(dirname "$0")/.."
SRC=${KAKUMA_SPLITS:-../few_tile_adaptation_check/data/kakuma_adapt}
mkdir -p reports/kakuma
for s in s0 s1 s2; do
  D=data/coco_kakuma_$s
  # always rebuilt from the source split, so a rebuilt split can never be shadowed by a stale conversion
  python scripts/convert_yolo_to_coco.py --src $SRC/$s --dst $D --replace > reports/kakuma/convert_$s.log 2>&1 || { echo "convert $s failed"; cat reports/kakuma/convert_$s.log; exit 1; }
  python - "$D/manifest.json" <<'PYEOF'
import json, sys
p = sys.argv[1]; m = json.load(open(p))
m["tile_ground_m"] = round(256 * 0.0497, 3); m["nominal_gsd_m"] = 0.0497   # the Kakuma tiles are 4.97 cm/px; empty tiles as staged, not re-weighted
for s in m["splits"].values(): s.setdefault("neg_scale", 1.0)
json.dump(m, open(p, "w"), indent=1)
PYEOF
  cp "$D/manifest.json" reports/kakuma/manifest_$s.json   # the training counts of the split, kept with the reports (data/ is not committed)
done
score() {  # weights model data report
  python scripts/evaluate_rfdetr.py --weights "$1" --model "$2" --data-dir "$3" --out "$4"
}
for s in s0 s1 s2; do
  D=data/coco_kakuma_$s
  score weights/rfdetr_s_512_s0_client.pth                     small $D reports/kakuma/eval_zs_client_s_$s.json
  score runs/zoomft_hardneg/checkpoint_best_total.pth           small $D reports/kakuma/eval_zs_hardneg_s_$s.json
  score runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth nano  $D reports/kakuma/eval_zs_n384_$s.json
done
for s in s0 s1 s2; do
  D=data/coco_kakuma_$s
  python scripts/train_rfdetr.py --data-dir $D --run kakuma_${s}_hardneg_s --init runs/zoomft_hardneg/checkpoint_best_total.pth --epochs 10 --lr 2e-5 --no-early-stop
  score runs/kakuma_${s}_hardneg_s/checkpoint_best_total.pth small $D reports/kakuma/eval_ft_hardneg_s_$s.json
  python scripts/train_rfdetr.py --data-dir $D --run kakuma_${s}_n384 --model nano --init runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth --epochs 10 --lr 2e-5 --no-early-stop
  score runs/kakuma_${s}_n384/checkpoint_best_total.pth nano $D reports/kakuma/eval_ft_n384_$s.json
  python scripts/train_rfdetr.py --data-dir $D --run kakuma_${s}_coco_s --epochs 20 --patience 5
  score runs/kakuma_${s}_coco_s/checkpoint_best_total.pth small $D reports/kakuma/eval_ft_coco_s_$s.json
done
python scripts/kakuma_summary.py
