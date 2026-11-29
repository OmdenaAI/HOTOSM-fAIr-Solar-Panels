"""Evaluate a DEIM-D-FINE checkpoint under the protocol in EVALUATION_PROTOCOL.md, mirroring scripts/evaluate_rfdetr.py.

    python scripts/evaluate_deim.py --weights deim/runs/deim_dfine_s_512/best_stg2.pth \
        --config deim/configs/deim_dfine_s_512_freetown.yml --data-dir data/coco_freetown \
        --out reports/eval_deim_dfine_s_512.json --save-preds reports/preds_deim_dfine_s_512.json

Same protocol, same code: the threshold is chosen on the validation split at native zoom with
solar_modeling.metrics.best_f1_conf and applied unchanged to test at z21 and at z20, z19, z18 (the `degrade` helper
of evaluate_rfdetr.py: tile downsampled by 2, 4, 8 and resized back to 256 px); predictions are kept down to
confidence 0.001; empty-tile false positives use the manifest `neg_scale`. Output JSON layout and printed lines are
those of evaluate_rfdetr.py (split-count check, validation at every zoom, test once), plus `config`, `epoch`
(the checkpoint's last epoch) and `params`.

The model is built from the training yaml (DEIM's YAMLConfig); weights are the EMA module when the checkpoint has
one; inference is fp32 in deploy mode. Preprocessing is the validation transform of the yaml (Resize to
eval_spatial_size, PIL -> float tensor in 0..1); the post-processor returns boxes in the 256 px tile frame.
Needs the DEIM environment because it imports the DEIM engine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "deim" / "DEIM"))

from evaluate_rfdetr import TILE, degrade, load_sets, score_split  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402


class DeimDetector:
    """A trained DEIM checkpoint with a predict() shaped like the one evaluate_rfdetr.py uses."""

    def __init__(self, config: Path, weights: Path, device: str):
        import torch
        from engine.core import YAMLConfig

        cfg = YAMLConfig(str(config), resume=str(weights))
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False  # the backbone comes from the checkpoint, not a download
        state = torch.load(str(weights), map_location="cpu", weights_only=False)
        sd = state["ema"]["module"] if "ema" in state else state["model"]
        cfg.model.load_state_dict(sd)
        self.model = cfg.model.deploy().to(device).eval()
        self.post = cfg.postprocessor.deploy().to(device).eval()
        self.shape = int(cfg.yaml_cfg["eval_spatial_size"][0])
        self.device = device
        self.epoch = state.get("last_epoch")
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def predict(self, imgs: list, shape: int, floor: float) -> list[list[tuple[tuple[float, float, float, float], float]]]:
        import torch
        from torchvision.transforms.v2 import functional as VF

        with torch.no_grad():
            x = torch.stack([VF.to_dtype(VF.to_image(VF.resize(im, [shape, shape])), torch.float32, scale=True) for im in imgs])
            x = x.to(self.device)
            sizes = torch.tensor([[TILE, TILE]] * len(imgs), device=self.device)
            labels, boxes, scores = self.post(self.model(x), sizes)
            labels, boxes, scores = labels.cpu(), boxes.cpu(), scores.cpu()
        out = []
        for lab, box, sco in zip(labels, boxes, scores):
            keep = (sco >= floor) & (lab == 0)
            out.append([(tuple(map(float, b)), float(s)) for b, s in zip(box[keep].tolist(), sco[keep].tolist())])
        return out


def predict(model: DeimDetector, images_dir: Path, ids: list[str], shift: int, shape: int, batch: int, floor: float) -> tuple[dict, float]:
    from PIL import Image

    preds, seconds = {}, 0.0
    for i in range(0, len(ids), batch):
        batch_ids = ids[i : i + batch]
        imgs = [degrade(Image.open(images_dir / f"{t}.png").convert("RGB"), shift) for t in batch_ids]
        t0 = time.perf_counter()
        dets = model.predict(imgs, shape, floor)
        seconds += time.perf_counter() - t0
        for t, d in zip(batch_ids, dets):
            preds[t] = d
    return preds, 1000 * seconds / max(len(ids), 1)


def run(a) -> None:
    import yaml

    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))["eval"]
    manifest, sets, tile_ground_m = load_sets(a.data_dir)
    model = DeimDetector(a.config, a.weights, a.device)
    shape = a.shape or model.shape
    floor = ev["pred_conf_floor"]

    def pf(images_dir, ids, shift):
        return predict(model, images_dir, ids, shift, shape, a.batch, floor)

    saved = {}
    val0, _ = pf(a.data_dir / "valid", list(sets["val"]["gts"]), 0)
    chosen = best_f1_conf(val0, sets["val"]["gts"], ev["conf_grid"], ev["iou"], sets["val"]["scale"])
    conf = chosen["conf"]
    val_full = evaluate(val0, sets["val"]["gts"], conf, tile_ground_m, ev["iou"], sets["val"]["scale"])
    report = dict(weights=str(a.weights), config=str(a.config), data=str(a.data_dir), model="DEIM-D-FINE-S", shape=shape,
                  epoch=model.epoch, params=model.num_params, splits=sets["splits"], conf_chosen_on_val=conf, val_at_native=chosen,
                  val_ap50=val_full["ap50"], val_ap50_weighted=val_full["ap50_weighted"], val={}, test={})
    print(f"val z21: AP50 {val_full['ap50']:.3f} (weighted {val_full['ap50_weighted']:.3f})  conf {conf}  F1 {chosen['f1']:.3f}")
    # validation at every zoom (choices are made here), then the test split once
    report["val"] = score_split(pf, a.data_dir / "valid", sets["val"]["gts"], sets["val"]["scale"], conf, ev, tile_ground_m,
                                ev["zoom_shifts"], saved, prefix="val")
    report["test"] = score_split(pf, a.data_dir / "test", sets["test"]["gts"], sets["test"]["scale"], conf, ev, tile_ground_m,
                                 ev["zoom_shifts"], saved, prefix="test")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if a.save_preds:
        a.save_preds.write_text(json.dumps(dict(shape=shape, conf_floor=floor, preds=saved)), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True, help="DEIM checkpoint (best_stg2.pth if it exists, else best_stg1.pth)")
    ap.add_argument("--config", type=Path, default=ROOT / "deim" / "configs" / "deim_dfine_s_512_freetown.yml", help="the training yaml")
    ap.add_argument("--data-dir", type=Path, required=True, help="COCO layout from scripts/convert_yolo_to_coco.py")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "eval_deim.json")
    ap.add_argument("--save-preds", type=Path, default=None, help="also save raw predictions (val z21, test z21..z18)")
    ap.add_argument("--shape", type=int, default=None, help="inference size; default = the yaml's eval_spatial_size")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if not (ROOT / "deim" / "DEIM" / "engine").is_dir():
        ap.error("DEIM clone not found at deim/DEIM; clone it and apply deim/patches/ first (see the README)")
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    if not a.config.exists():
        ap.error(f"config not found: {a.config}")
    if not (a.data_dir / "manifest.json").exists():
        ap.error(f"{a.data_dir} has no manifest.json; run scripts/convert_yolo_to_coco.py first")
    run(a)


if __name__ == "__main__":
    main()
