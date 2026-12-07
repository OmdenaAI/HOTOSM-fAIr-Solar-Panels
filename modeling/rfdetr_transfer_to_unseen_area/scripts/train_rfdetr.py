"""Train RF-DETR-S or RF-DETR-N on a COCO layout with the client's recipe, adapted to a 6 GB GPU; --init fine-tunes a
checkpoint instead of starting from the COCO base weights.

    python scripts/train_rfdetr.py --data-dir data/coco_freetown --run rfdetr_s_512_s0_local
    python scripts/train_rfdetr.py --data-dir data/coco_freetown_zoomaug --run rfdetr_s_512_zoomaug --epochs 20
    python scripts/train_rfdetr.py --data-dir data/coco_freetown --run smoke --smoke     # 1 epoch, 64 tiles: plumbing only
    python scripts/train_rfdetr.py --data-dir data/coco_freetown_zoomft --run zoomft_from_client         --init weights/rfdetr_s_512_s0_client.pth --epochs 4 --lr 2e-5 --no-early-stop   # short fine-tune
    python scripts/train_rfdetr.py --data-dir data/coco_freetown --run rfdetr_s_512_online40_fix     --online-degrade 0.5 --epochs 40 --patience 10 --ema-early-stop --scheduler cosine    # long schedule, online zoom aug

The base recipe is weights/rfdetr_s_512_s0_client_config.json (the client's run: lr 1e-4, 20 epochs, EMA, early stopping
patience 5, multi-scale per batch, H/V flips). Differences here, all recorded in the run's train_config.json:
  * batch 4 x grad_accum 4 (same effective batch 16) so RF-DETR-S fits in 6 GB;
  * paths point at this folder; run_test stays off (test is scored once by scripts/evaluate_rfdetr.py).
Checkpoints land in runs/<run>/; evaluate checkpoint_best_total.pth with scripts/evaluate_rfdetr.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG = ROOT / "weights" / "rfdetr_s_512_s0_client_config.json"
PRETRAINED = {"small": ROOT / "weights" / "rf-detr-small.pth", "nano": ROOT / "weights" / "rf-detr-nano.pth"}


def build_smoke_dataset(src: Path, dst: Path, n: int = 64) -> None:
    """A tiny copy of the dataset (first n images of each split, positives first) for a plumbing check."""
    if dst.exists():
        shutil.rmtree(dst)
    for split in ("train", "valid", "test"):
        coco = json.loads((src / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        with_ann = {a["image_id"] for a in coco["annotations"]}
        images = sorted(coco["images"], key=lambda im: im["id"] not in with_ann)[:n]
        keep = {im["id"] for im in images}
        (dst / split).mkdir(parents=True)
        for im in images:
            shutil.copy2(src / split / im["file_name"], dst / split / im["file_name"])
        coco["images"] = images
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
        (dst / split / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    shutil.copy2(src / "manifest.json", dst / "manifest.json")


def main() -> None:
    # rfdetr prints a box-drawing metrics table after each validation; the Windows console codec cannot encode it
    if os.name == "nt" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--run", required=True, help="name of the run folder under runs/")
    ap.add_argument("--model", choices=list(PRETRAINED), default="small", help="RF-DETR size (nano: 384 px native, half the FLOPs)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=None, help="training input size, multiple of 32 (client: 512)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 64 tiles per split, to check the pipeline")
    ap.add_argument("--init", type=Path, default=None, help="start from this checkpoint instead of the COCO base weights")
    ap.add_argument("--no-early-stop", action="store_true", help="run every epoch; the best epoch is still kept by val mAP")
    ap.add_argument("--online-degrade", type=float, default=0.0, metavar="P",
                    help="online zoom degradation: Albumentations Downscale (Lanczos down, cubic back) to one of "
                         "--online-degrade-scales on a fraction P of training tiles, a fresh draw every epoch; "
                         "replaces the offline degraded copies")
    ap.add_argument("--online-degrade-scales", default="0.0625,0.125,0.25",
                    help="Downscale factors of the resized (512 px) tile, drawn with equal probability: 0.25 = z20, "
                         "0.125 = z19, 0.0625 = z18 for a 256 px source (factors of 0.5 and above never reach z18)")
    ap.add_argument("--ema-early-stop", action="store_true", help="early stopping watches the EMA model's val mAP (noisier raw model otherwise)")
    ap.add_argument("--scheduler", choices=["step", "cosine"], default=None, help="lr schedule (client: step)")
    a = ap.parse_args()

    if not (a.data_dir / "manifest.json").exists() or not (a.data_dir / "train" / "_annotations.coco.json").exists():
        raise SystemExit(f"{a.data_dir} is not a COCO layout with a manifest.json; run scripts/convert_yolo_to_coco.py first")
    if not BASE_CONFIG.exists():
        raise SystemExit(f"{BASE_CONFIG} missing: the client's training config (the recipe every run starts from); it is "
                         "committed with the training tasks")
    pretrained = PRETRAINED[a.model]
    if a.init is None and not pretrained.exists():  # a fine-tune starts from --init and never reads the base weights
        raise SystemExit(f"{pretrained} missing: rfdetr downloads it on first use into ~/.roboflow/models; copy it here "
                         "so every run starts from the same file")

    from rfdetr import RFDETRNano, RFDETRSmall
    from rfdetr.config import TrainConfig
    model_cls = {"small": RFDETRSmall, "nano": RFDETRNano}[a.model]

    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))["train_config"]
    cfg = {k: v for k, v in base.items() if k in TrainConfig.model_fields}
    data_dir = a.data_dir
    if a.smoke:
        data_dir = ROOT / "data" / "_smoke"
        build_smoke_dataset(a.data_dir, data_dir)
    out = ROOT / "runs" / a.run
    cfg.update(
        dataset_dir=str(data_dir), output_dir=str(out), batch_size=a.batch, grad_accum_steps=a.grad_accum,
        seed=a.seed, num_workers=a.workers, run_test=False, tensorboard=False, wandb=False,
    )
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.patience:
        cfg["early_stopping_patience"] = a.patience
    if a.lr:
        cfg["lr"] = a.lr
        cfg["lr_encoder"] = a.lr * base["lr_encoder"] / base["lr"]  # keep the client's encoder/decoder ratio (1.5)
    if a.online_degrade:
        import cv2
        # The Downscale factor applies to the tile AFTER the resize to the training scale (~512 px), not to the 256 px
        # source: 1/8 of 512 is 64 px, which is only z19 of a 256 px tile. Factors of a 512 px tile: 0.25 = z20,
        # 0.125 = z19, 0.0625 = z18, one zoom drawn at a time with equal probability, Lanczos down and cubic back as in
        # the offline degraded copies and in the evaluation protocol.
        scales = [float(x) for x in a.online_degrade_scales.split(",")]
        one = [dict(Downscale=dict(scale_range=[s, s], interpolation_pair=dict(downscale=cv2.INTER_LANCZOS4, upscale=cv2.INTER_CUBIC), p=1.0))
               for s in scales]
        cfg["aug_config"] = dict(cfg.get("aug_config") or {}, OneOf=dict(transforms=one, p=a.online_degrade))
    if a.ema_early_stop:
        cfg["early_stopping_use_ema"] = True
    if a.scheduler:
        cfg["lr_scheduler"] = a.scheduler
    if a.smoke or a.no_early_stop:
        cfg["early_stopping"] = False
    if a.smoke:
        cfg["epochs"] = 1
    if a.init and not a.init.exists():
        raise SystemExit(f"--init checkpoint not found: {a.init}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_config_requested.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    model_kwargs = dict(pretrain_weights=str(a.init or pretrained))
    cfg["notes"] = dict(init=str(a.init or pretrained), data=str(a.data_dir), trial="rfdetr", model=a.model)
    if a.resolution:
        model_kwargs["resolution"] = a.resolution
    model = model_cls(**model_kwargs)
    model.train(**cfg)
    print("done:", out)


if __name__ == "__main__":
    main()
