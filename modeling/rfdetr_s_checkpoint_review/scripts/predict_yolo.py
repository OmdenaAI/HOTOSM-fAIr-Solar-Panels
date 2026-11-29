"""Save raw YOLO predictions (conf >= 0.001) in the same JSON layout as scripts/evaluate_rfdetr.py --save-preds, and
optionally score them under the same protocol into a report with the same layout as the RF-DETR reports.

    python scripts/predict_yolo.py --weights weights/yolo11s_coco_seed0_320_best.pt --data-dir data/coco_freetown \
        --imgsz 320 --out reports/preds_yolo11s_s0_320.json --report reports/eval_yolo11s_s0_320.json

The predictions feed scripts/score_analysis.py (how the two detector families score the same small panels) and the
comparison task. The report (--report) applies the protocol exactly as evaluate_rfdetr.py does: split counts checked
against manifest.json and the image files, confidence chosen on native-zoom validation from the grid in
configs/eval.yaml, validation scored at every zoom (`val`), the test split scored once at zoom 21 to 18 (`test`),
empty-tile false positives weighted by the manifest neg_scale, AP50 plain and weighted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_rfdetr import SPLIT_DIRS, degrade, load_sets, score_split  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="COCO layout from scripts/convert_yolo_to_coco.py")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--nms-iou", type=float, default=0.45)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True, help="predictions JSON (val and test, z21..z18)")
    ap.add_argument("--report", type=Path, default=None, help="also write the protocol report in the RF-DETR layout")
    a = ap.parse_args()
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")

    import yaml
    from PIL import Image
    from ultralytics import YOLO

    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest, sets, tile_ground_m = load_sets(a.data_dir)
    model = YOLO(str(a.weights))
    floor = ev["pred_conf_floor"]

    def pf(images_dir: Path, ids: list[str], shift: int) -> tuple[dict, float]:
        preds, seconds = {}, 0.0
        for i in range(0, len(ids), 32):
            batch_ids = ids[i : i + 32]
            imgs = [degrade(Image.open(images_dir / f"{t}.png").convert("RGB"), shift) for t in batch_ids]
            t0 = time.perf_counter()
            results = model.predict(imgs, imgsz=a.imgsz, conf=floor, iou=a.nms_iou, device=a.device, verbose=False)
            seconds += time.perf_counter() - t0
            for t, r in zip(batch_ids, results):
                preds[t] = [(tuple(b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        return preds, 1000 * seconds / max(len(ids), 1)

    saved = {}
    val0, _ = pf(a.data_dir / SPLIT_DIRS["val"], list(sets["val"]["gts"]), 0)
    chosen = best_f1_conf(val0, sets["val"]["gts"], ev["conf_grid"], ev["iou"], sets["val"]["scale"])
    conf = chosen["conf"]
    val_full = evaluate(val0, sets["val"]["gts"], conf, tile_ground_m, ev["iou"], sets["val"]["scale"])
    print(f"val z21: AP50 {val_full['ap50']:.3f} (weighted {val_full['ap50_weighted']:.3f})  conf {conf}  F1 {chosen['f1']:.3f}")
    report = dict(weights=str(a.weights), data=str(a.data_dir), model="YOLO11s", shape=a.imgsz, nms_iou=a.nms_iou,
                  splits=sets["splits"], conf_chosen_on_val=conf, val_at_native=chosen, val_ap50=val_full["ap50"],
                  val_ap50_weighted=val_full["ap50_weighted"], val={}, test={})
    report["val"] = score_split(pf, a.data_dir / SPLIT_DIRS["val"], sets["val"]["gts"], sets["val"]["scale"], conf, ev, tile_ground_m,
                                ev["zoom_shifts"], saved, prefix="val")
    report["test"] = score_split(pf, a.data_dir / SPLIT_DIRS["test"], sets["test"]["gts"], sets["test"]["scale"], conf, ev, tile_ground_m,
                                 ev["zoom_shifts"], saved, prefix="test")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(shape=a.imgsz, conf_floor=floor, preds=saved)), encoding="utf-8")
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"written {a.report}")


if __name__ == "__main__":
    main()
