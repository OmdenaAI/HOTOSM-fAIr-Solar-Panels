"""EfficientNet challenger: Faster R-CNN with an EfficientNet backbone and FPN, same data and protocol as the YOLO runs.

    python scripts/effnet_detector.py --backbone b3 --epochs 20 --name effnet_b3_frcnn

Why this exists: a teammate reported that an EfficientNet backbone with a Detectron-style detection head beat YOLO on
this task. This is a controlled test of that claim on the Freetown benchmark: same train/val/test tiles, same
320 px input size, same metric code (`solar_modeling.metrics`, threshold chosen on validation, test scored once, zoom
shifts z21 to z18). Writes the same report JSON as `evaluate_yolo.py`, so `run_combination_v2.py --summarize`-style tables line up.

Model: torchvision FasterRCNN; backbone = EfficientNet features (ImageNet weights) at strides 4, 8, 16 and 32 into an FPN
of 128 channels (plus a pooled level); anchors of 16 to 384 px. torchvision resizes the 256 px tile to the input size, so boxes come back in tile pixels.
Needs torch + torchvision (conda env `torch`). The ImageNet weights are read from the torch hub cache
(`~/.cache/torch/hub/checkpoints/efficientnet_<b>_rwightman-*.pth`), downloaded there beforehand if the environment cannot fetch them.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import BackboneWithFPN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402

TILE = 256
RETURN_LAYERS = {"2": "0", "3": "1", "5": "2", "7": "3"}  # EfficientNet feature stages at strides 4, 8, 16, 32


def collate(batch):
    return tuple(zip(*batch))


class YoloFolder(Dataset):
    def __init__(self, root: Path, split: str, train: bool, limit: int | None = None, extra: tuple = ()):
        self.images = sorted((root / "images" / split).glob("*.png"))
        if limit:
            self.images = self.images[:: max(1, len(self.images) // limit)][:limit]
        for folder in extra:  # extra training tiles, a folder with images/ and labels/ (train split only)
            self.images += sorted((Path(folder) / "images").glob("*.png"))
        self.train = train

    def __len__(self) -> int:
        return len(self.images)

    def boxes(self, image_path: Path) -> np.ndarray:
        if image_path.parent.name == "images":  # extra tiles: <folder>/images/x.png, <folder>/labels/x.txt
            label = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        else:  # raw split: <root>/images/<split>/x.png, <root>/labels/<split>/x.txt
            label = image_path.parent.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
        rows = [list(map(float, l.split())) for l in label.read_text().splitlines() if l.strip()]
        if not rows:
            return np.zeros((0, 4), np.float32)
        a = np.array(rows, np.float32)[:, 1:5] * TILE
        return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], axis=1)

    def __getitem__(self, i: int):
        path = self.images[i]
        img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0
        boxes = torch.from_numpy(self.boxes(path))
        if self.train:
            if random.random() < 0.5:
                img = img.flip(-1)
                boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([TILE, 0, TILE, 0])
            if random.random() < 0.5:
                img = img.flip(-2)
                boxes = boxes[:, [0, 3, 2, 1]] * torch.tensor([1, -1, 1, -1]) + torch.tensor([0, TILE, 0, TILE])
            img = (img * random.uniform(0.8, 1.2)).clamp(0, 1)
        return img, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def build_model(backbone: str, imgsz: int, pretrained: bool = True) -> FasterRCNN:
    ctor = getattr(torchvision.models, f"efficientnet_{backbone}")
    weights = getattr(torchvision.models, f"EfficientNet_{backbone.upper()}_Weights").IMAGENET1K_V1 if pretrained else None
    feats = ctor(weights=weights).features
    with torch.no_grad():
        channels = [o.shape[1] for o in torchvision.models._utils.IntermediateLayerGetter(feats, RETURN_LAYERS)(torch.zeros(1, 3, 224, 224)).values()]
    body = BackboneWithFPN(feats, RETURN_LAYERS, channels, out_channels=128)
    anchors = AnchorGenerator(sizes=((16, 24), (32, 48), (64, 96), (128, 192), (256, 384)), aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    return FasterRCNN(
        body, num_classes=2, rpn_anchor_generator=anchors, min_size=imgsz, max_size=imgsz,
        box_score_thresh=0.01, box_nms_thresh=0.45, box_detections_per_img=100,
    )


def degrade(img: Image.Image, shift: int) -> Image.Image:
    if shift == 0:
        return img
    return img.resize((TILE >> shift, TILE >> shift), Image.LANCZOS).resize((TILE, TILE), Image.BICUBIC)


@torch.no_grad()
def predict(model, images_dir: Path, ids: list[str], shift: int, device: str, batch: int = 32):
    model.eval()
    preds = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        tensors = [
            torch.from_numpy(np.asarray(degrade(Image.open(images_dir / f"{t}.png").convert("RGB"), shift)).copy()).permute(2, 0, 1).float().div(255).to(device)
            for t in chunk
        ]
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            outputs = model(tensors)
        for t, o in zip(chunk, outputs):
            preds[t] = [(tuple(b), float(s)) for b, s in zip(o["boxes"].float().cpu().tolist(), o["scores"].float().cpu().tolist())]
    return preds


def read_gts(labels_dir: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    gts = {}
    for f in sorted(labels_dir.glob("*.txt")):
        rows = [list(map(float, l.split())) for l in f.read_text().splitlines() if l.strip()]
        gts[f.stem] = [((xc - w / 2) * TILE, (yc - h / 2) * TILE, (xc + w / 2) * TILE, (yc + h / 2) * TILE) for _, xc, yc, w, h in rows]
    return gts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="b3", help="EfficientNet size: b0 .. b7")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "yolo_freetown")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--name", default="effnet_b3_frcnn")
    ap.add_argument("--limit", type=int, default=None, help="use only this many train and val tiles (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-train", nargs="*", default=[], help="folders with images/ and labels/ of extra training tiles (offline augmentation)")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "runs" / a.name
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tile_ground_m = manifest["tile_ground_m"]

    train_set = YoloFolder(a.data_dir, "train", True, a.limit, tuple(a.extra_train))
    loader = DataLoader(train_set, batch_size=a.batch, shuffle=True, num_workers=2, collate_fn=collate, drop_last=True)
    val_gts = read_gts(a.data_dir / "labels" / "val")
    val_ids = sorted(val_gts)
    if a.limit:
        val_ids = val_ids[:: max(1, len(val_ids) // a.limit)][: a.limit]
        val_gts = {t: val_gts[t] for t in val_ids}
    val_scale = manifest["splits"]["val"].get("neg_scale", 1.0)

    model = build_model(a.backbone, a.imgsz).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"EfficientNet-{a.backbone} Faster R-CNN, {n_params:.1f} M parameters, input {a.imgsz}px, device {device}", flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    total_steps = a.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=a.lr, total_steps=total_steps, pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best_ap, history, t0 = -1.0, [], time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        for images, targets in loader:
            images = [i.to(device) for i in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = sum(model(images, targets).values())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss))
        preds = predict(model, a.data_dir / "images" / "val", val_ids, 0, device)
        ap50 = evaluate(preds, val_gts, 0.3, tile_ground_m, 0.5, val_scale)["ap50"]
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_ap50=ap50))
        print(f"epoch {epoch}/{a.epochs}  loss {np.mean(losses):.3f}  val AP50 {ap50:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if ap50 > best_ap:
            best_ap = ap50
            torch.save(model.state_dict(), out_dir / "best.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    val_preds = predict(model, a.data_dir / "images" / "val", val_ids, 0, device)
    chosen = best_f1_conf(val_preds, val_gts, [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7], 0.5, val_scale)
    conf = chosen["conf"]
    test_gts = read_gts(a.data_dir / "labels" / "test")
    if a.limit:  # smoke test: score a small subset of the test split
        keep = sorted(test_gts)[:: max(1, len(test_gts) // a.limit)][: a.limit]
        test_gts = {t: test_gts[t] for t in keep}
    test_scale = manifest["splits"]["test"].get("neg_scale", 1.0)
    report = dict(weights=str(out_dir / "best.pt"), data=str(a.data_dir), conf_chosen_on_val=conf, val_at_native=chosen, test={}, params_m=round(n_params, 1))
    for shift in (0, 1, 2, 3):
        preds = predict(model, a.data_dir / "images" / "test", sorted(test_gts), shift, device)
        r = report["test"][f"z{21 - shift}"] = evaluate(preds, test_gts, conf, tile_ground_m, 0.5, test_scale)
        print(f"z{21 - shift}: AP50 {r['ap50']:.3f}  P {r['at_conf']['precision']:.3f}  R {r['at_conf']['recall']:.3f}  F1 {r['at_conf']['f1']:.3f}", flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"eval_{a.name}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
