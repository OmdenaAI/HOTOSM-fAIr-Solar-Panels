"""Fusion check: weighted box fusion of two models' saved predictions, scored under the protocol (no GPU).

    python scripts/fuse_preds.py --preds reports/preds_zoomft_from_client_512.json reports/preds_rfdetr_s_512_zoomaug.json \
        --out reports/fusion_zoomft_zoomaug.json

Boxes from the two models are clustered per tile at IoU >= 0.55 (greedy, highest score first); each cluster becomes
one box with score-weighted coordinates and score = mean over models of each model's best score in the cluster, so a
box only one model found keeps half its score. The threshold is then chosen on fused native validation and applied to every zoom, as the
protocol requires. Cost at inference: both models (2x).
Needs data/coco_freetown (scripts/convert_yolo_to_coco.py) and the two prediction files (not committed because of
their size; available on request, or written by the scorers of the trial folders with --save-preds).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_rfdetr import read_coco_gts  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate, iou  # noqa: E402


def wbf(lists: list[list], thr: float = 0.55) -> list:
    """Each cluster keeps one box per model (its best-scoring member): RF-DETR emits several near-duplicate low-score
    boxes per object, and summing them all would inflate the fused score. Fused score = mean over models of that
    model's best score in the cluster (0 when a model has none)."""
    boxes = sorted(((tuple(b), float(s), k) for k, ps in enumerate(lists) for b, s in ps), key=lambda x: -x[1])
    clusters: list[dict] = []
    for b, s, k in boxes:
        for c in clusters:
            if iou(c["box"], b) >= thr:
                if k not in c["m"]:
                    c["m"][k] = (b, s)
                    w = sum(s_ for _, s_ in c["m"].values())
                    c["box"] = tuple(sum(bb[i] * s_ for bb, s_ in c["m"].values()) / w for i in range(4))
                break
        else:
            clusters.append(dict(box=b, m={k: (b, s)}))
    n = len(lists)
    return [(c["box"], sum(s for _, s in c["m"].values()) / n) for c in clusters]


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, nargs=2, required=True)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "coco_freetown")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iou-fuse", type=float, default=0.55)
    ap.add_argument("--floor", type=float, default=0.01,
                    help="drop boxes under this score before fusion (RF-DETR emits ~280 boxes/tile at 0.001); the "
                         "threshold grid starts at 0.05, so only the far tail of the AP curve is affected")
    a = ap.parse_args()
    for p in a.preds:
        if not p.exists():
            ap.error(f"prediction file not found: {p} (saved by evaluate_rfdetr.py --save-preds)")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")
    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tgm = manifest["tile_ground_m"]
    gts = {"val": read_coco_gts(a.data_dir / "valid" / "_annotations.coco.json"),
           "test": read_coco_gts(a.data_dir / "test" / "_annotations.coco.json")}
    scale = {"val": manifest["splits"]["val"]["neg_scale"], "test": manifest["splits"]["test"]["neg_scale"]}
    srcs = [json.loads(p.read_text(encoding="utf-8"))["preds"] for p in a.preds]

    fused = {}
    for key in srcs[0]:
        fused[key] = {t: wbf([[(b, s) for b, s in src[key].get(t, []) if s >= a.floor] for src in srcs], a.iou_fuse)
                      for t in srcs[0][key]}
    chosen = best_f1_conf(fused["val_z21"], gts["val"], ev["conf_grid"], ev["iou"], scale["val"])
    conf = chosen["conf"]
    report = dict(preds=[str(p) for p in a.preds], floor=a.floor, conf_chosen_on_val=conf, val=chosen, test={})
    print(f"fusion of {[p.name for p in a.preds]}: conf {conf}  val F1 {chosen['f1']:.3f}")
    for key in [k for k in fused if k.startswith("test_")]:
        r = evaluate(fused[key], gts["test"], conf, tgm, ev["iou"], scale["test"])
        report["test"][key[5:]] = r
        print(f"  {key[5:]}: AP50 {r['ap50']:.3f} (weighted {r['ap50_weighted']:.3f})  P {r['at_conf']['precision']:.3f}  "
              f"R {r['at_conf']['recall']:.3f}  F1 {r['at_conf']['f1']:.3f}  R<16 {r['recall_by_size']['<16px']['recall']:.2f}  "
              f"FP boxes {r['negatives']['fp']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
