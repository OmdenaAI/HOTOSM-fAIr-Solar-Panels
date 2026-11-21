"""EfficientNet challenger: Faster R-CNN with an EfficientNet backbone and FPN, same data and protocol as the YOLO runs.

    python scripts/effnet_detector.py --backbone b3 --epochs 20 --name effnet_b3_frcnn

Why this exists: the claim that an EfficientNet backbone with a Detectron-style detection head beats YOLO on
this task. This is a controlled test of that claim on the Freetown benchmark: same train/val/test tiles, same
320 px input size, same metric code (`solar_modeling.metrics`).

Model: torchvision FasterRCNN; backbone = EfficientNet features (ImageNet weights) at strides 4, 8, 16 and 32 into an FPN
of 128 channels (plus a pooled level); anchors of 16 to 384 px. torchvision resizes the 256 px tile to the input size,
so boxes come back in tile pixels.

Scoring (`score_checkpoint`, also used by `effnet_rescore.py`):
  * Every image of a split is scored. An empty label file is a negative tile; an image without a label file stops the run
    unless `--missing-labels negative` is given, a label file without an image always stops it, and the tile and box
    counts are checked against `manifest.json`.
  * The confidence is chosen on the validation split at native zoom from the grid `CONF_GRID` (0.05 to 0.98) and applied
    unchanged to the test split and to every degraded zoom. Validation is scored at every zoom too, so choices can be made
    on validation (EVALUATION_PROTOCOL.md rule 9) and test is read once afterwards.
  * Each zoom shift s downsamples the 256 px tile by 2**s (z21 -> z20/z19/z18) and resizes it back.
  * Empty tiles are a sample of the real ones; precision is re-weighted with the manifest `neg_scale`.
The report records the input size and the tile counts next to the scores.

Needs torch + torchvision. The ImageNet weights are read from the torch hub cache
(`~/.cache/torch/hub/checkpoints/efficientnet_<b>_rwightman-*.pth`); use `--no-pretrained` to build without them.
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
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
RETURN_LAYERS = {"2": "0", "3": "1", "5": "2", "7": "3"}  # EfficientNet feature stages at strides 4, 8, 16 and 32
CONF_GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98]
ORIGINAL_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]  # the first run stopped at 0.70
ZOOM_SHIFTS = (0, 1, 2, 3)  # z21, z20, z19, z18
NMS_IOU = 0.45
IOU = 0.5


def collate(batch):
    return tuple(zip(*batch))


def spaced(items: list, limit: int | None) -> list:
    """`limit` evenly spaced items (all of them when limit is None or not smaller than the list)."""
    if not limit or limit >= len(items):
        return list(items)
    return [items[int(i * len(items) / limit)] for i in range(limit)]


# ---------------------------------------------------------------------------------------- data


def read_gts(labels_dir: Path) -> dict[str, list[tuple[float, float, float, float]]]:
    """Boxes per label-file stem, in tile pixels. An empty file gives an empty list."""
    gts = {}
    for f in sorted(labels_dir.glob("*.txt")):
        rows = [list(map(float, line.split())) for line in f.read_text().splitlines() if line.strip()]
        gts[f.stem] = [((xc - w / 2) * TILE, (yc - h / 2) * TILE, (xc + w / 2) * TILE, (yc + h / 2) * TILE) for _, xc, yc, w, h in rows]
    return gts


def list_images(images_dir: Path) -> dict[str, Path]:
    if not images_dir.is_dir():
        return {}
    return {p.stem: p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES}


def read_split(data_dir: Path, split: str, manifest: dict | None = None, missing_labels: str = "error"):
    """Ground truth for every image of a split, reconciled with the label files and the manifest.

    Returns (gts keyed by image stem, image path per stem, counts). Raises SystemExit with a clear message when images
    and labels disagree or when the counts differ from manifest.json.
    """
    images = list_images(data_dir / "images" / split)
    if not images:
        raise SystemExit(f"{split}: no images in {data_dir / 'images' / split}")
    labels = read_gts(data_dir / "labels" / split)
    orphans = sorted(set(labels) - set(images))
    if orphans:
        raise SystemExit(f"{split}: {len(orphans)} label files have no image (first: {orphans[:3]}); restage the dataset")
    unlabelled = [s for s in images if s not in labels]
    if unlabelled and missing_labels != "negative":
        raise SystemExit(
            f"{split}: {len(unlabelled)} images have no label file (first: {unlabelled[:3]}). An empty label file marks a "
            "negative tile; pass --missing-labels negative to score these images as negatives, or restage the dataset.")
    gts = {s: labels.get(s, []) for s in images}
    counts = dict(images=len(images), label_files=len(labels), images_without_label=len(unlabelled),
                  positive_tiles=sum(1 for b in gts.values() if b), boxes=sum(len(b) for b in gts.values()))
    expected = (manifest or {}).get("splits", {}).get(split, {})
    if expected:
        want = dict(positive_tiles=expected.get("positives"), boxes=expected.get("boxes"))
        if expected.get("positives") is not None and expected.get("negatives") is not None:
            want["images"] = expected["positives"] + expected["negatives"]
        bad = {k: dict(found=counts[k], manifest=v) for k, v in want.items() if v is not None and counts[k] != v}
        if bad:
            raise SystemExit(f"{split}: tiles on disk do not match manifest.json: {bad}; restage the dataset")
        counts["manifest_checked"] = sorted(k for k, v in want.items() if v is not None)
    return gts, images, counts


def load_manifest(data_dir: Path) -> dict:
    path = data_dir / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"{data_dir} holds no manifest.json: stage the converted Freetown dataset first (see the README)")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "tile_ground_m" not in manifest or not {"val", "test"} <= set(manifest.get("splits", {})):
        raise SystemExit(f"{path} lacks tile_ground_m or the val and test splits: restage the dataset")
    return manifest


class YoloFolder(Dataset):
    def __init__(self, root: Path, split: str, train: bool, limit: int | None = None):
        self.images = spaced(sorted(list_images(root / "images" / split).values()), limit)
        self.labels = root / "labels" / split
        self.train = train

    def __len__(self) -> int:
        return len(self.images)

    def boxes(self, stem: str) -> np.ndarray:
        rows = [list(map(float, line.split())) for line in (self.labels / f"{stem}.txt").read_text().splitlines() if line.strip()]
        if not rows:
            return np.zeros((0, 4), np.float32)
        a = np.array(rows, np.float32)[:, 1:5] * TILE
        return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], axis=1)

    def __getitem__(self, i: int):
        path = self.images[i]
        img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0
        boxes = torch.from_numpy(self.boxes(path.stem))
        if self.train:
            if random.random() < 0.5:
                img = img.flip(-1)
                boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([TILE, 0, TILE, 0])
            if random.random() < 0.5:
                img = img.flip(-2)
                boxes = boxes[:, [0, 3, 2, 1]] * torch.tensor([1, -1, 1, -1]) + torch.tensor([0, TILE, 0, TILE])
            img = (img * random.uniform(0.8, 1.2)).clamp(0, 1)
        return img, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


# ---------------------------------------------------------------------------------------- model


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
        box_score_thresh=0.01, box_nms_thresh=NMS_IOU, box_detections_per_img=100,
    )


def degrade(img: Image.Image, shift: int) -> Image.Image:
    if shift == 0:
        return img
    return img.resize((TILE >> shift, TILE >> shift), Image.LANCZOS).resize((TILE, TILE), Image.BICUBIC)


@torch.no_grad()
def predict(model, paths: dict[str, Path], ids: list[str], shift: int, device: str, batch: int = 32):
    model.eval()
    preds = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        tensors = [
            torch.from_numpy(np.asarray(degrade(Image.open(paths[t]).convert("RGB"), shift)).copy()).permute(2, 0, 1).float().div(255).to(device)
            for t in chunk
        ]
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            outputs = model(tensors)
        for t, o in zip(chunk, outputs):
            preds[t] = [(tuple(b), float(s)) for b, s in zip(o["boxes"].float().cpu().tolist(), o["scores"].float().cpu().tolist())]
    return preds


# ---------------------------------------------------------------------------------------- scoring


def score_checkpoint(model, data_dir: Path, imgsz: int, device: str, grid: list[float], *, weights: str, missing_labels: str = "error",
                     limit: int | None = None) -> dict:
    """Score a model on the validation and test splits at every zoom; the confidence comes from validation at native zoom."""
    manifest = load_manifest(data_dir)
    ground_m = manifest["tile_ground_m"]
    sets, counts = {}, {}
    for split in ("val", "test"):
        gts, paths, counts[split] = read_split(data_dir, split, manifest, missing_labels) if not limit else _subset(data_dir, split, manifest, limit)
        sets[split] = dict(gts=gts, paths=paths, ids=sorted(gts), scale=manifest["splits"][split].get("neg_scale", 1.0))
    val = sets["val"]
    chosen = best_f1_conf(predict(model, val["paths"], val["ids"], 0, device), val["gts"], grid, IOU, val["scale"])
    conf = chosen["conf"]
    report = dict(weights=weights, data=data_dir.name, imgsz=imgsz, splits=counts, missing_labels=missing_labels, conf_chosen_on_val=conf,
                  grid=grid, val_at_native=chosen, val={}, test={})
    for split in ("val", "test"):
        s = sets[split]
        for shift in ZOOM_SHIFTS:
            z = f"z{21 - shift}"
            preds = predict(model, s["paths"], s["ids"], shift, device)
            r = report[split][z] = evaluate(preds, s["gts"], conf, ground_m, IOU, s["scale"])
            print(f"{split} {z}: AP50 {r['ap50']:.3f}  P {r['at_conf']['precision']:.3f}  R {r['at_conf']['recall']:.3f}  F1 {r['at_conf']['f1']:.3f}", flush=True)
    return report


def _subset(data_dir: Path, split: str, manifest: dict, limit: int):
    """Smoke test only: a small evenly spaced subset of a split, without the manifest count check."""
    images = list_images(data_dir / "images" / split)
    labels = read_gts(data_dir / "labels" / split)
    stems = spaced(sorted(images), limit)
    gts = {s: labels.get(s, []) for s in stems}
    return gts, {s: images[s] for s in stems}, dict(images=len(stems), subset=True, manifest_checked=[])


def load_checkpoint(path: Path, backbone: str, imgsz: int, device: str):
    model = build_model(backbone, imgsz, pretrained=False).to(device)
    try:
        model.load_state_dict(torch.load(path, map_location=device))
    except Exception as err:  # empty, truncated or a checkpoint of another backbone or size
        raise SystemExit(f"{path} is not a valid {backbone} checkpoint for {imgsz} px ({type(err).__name__})") from None
    return model


# ---------------------------------------------------------------------------------------- training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backbone", default="b3", help="EfficientNet size: b0 .. b7")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "yolo_freetown")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16, help="use 8 on a 6 GB GPU")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--name", default="effnet_b3_frcnn")
    ap.add_argument("--limit", type=int, default=None, help="use only this many train, val and test tiles (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true", help="do not load ImageNet weights (tests)")
    ap.add_argument("--missing-labels", choices=("error", "negative"), default="error",
                    help="an image without a label file: stop (default) or score it as a negative tile")
    a = ap.parse_args()

    manifest = load_manifest(a.data_dir)  # fail early, before anything is created
    for split in ("train", "val", "test"):
        if not list_images(a.data_dir / "images" / split):
            raise SystemExit(f"{split}: no images in {a.data_dir / 'images' / split}: stage the Freetown dataset first (see the README)")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "runs" / a.name
    report_path = ROOT / "reports" / f"eval_{a.name}{'_smoke' if a.limit else ''}_widegrid.json"
    if out_dir.exists() or report_path.exists():
        raise SystemExit(f"{out_dir if out_dir.exists() else report_path} exists: choose another --name or remove it")
    if a.limit:
        print(f"smoke test: {a.limit} tiles per split, manifest check skipped, report written to {report_path.name}", flush=True)

    train_set = YoloFolder(a.data_dir, "train", True, a.limit)
    loader = DataLoader(train_set, batch_size=a.batch, shuffle=True, num_workers=0 if a.limit else 2, collate_fn=collate, drop_last=True)
    if len(loader) == 0:
        raise SystemExit(f"fewer train tiles ({len(train_set)}) than --batch {a.batch}: lower --batch or raise --limit")
    out_dir.mkdir(parents=True)
    val_gts, val_paths, _ = read_split(a.data_dir, "val", None if a.limit else manifest, a.missing_labels)
    val_ids = sorted(val_gts)
    if a.limit:
        val_ids = spaced(val_ids, a.limit)
        val_gts = {t: val_gts[t] for t in val_ids}
    val_scale = manifest["splits"]["val"].get("neg_scale", 1.0)
    ground_m = manifest["tile_ground_m"]

    model = build_model(a.backbone, a.imgsz, pretrained=not a.no_pretrained).to(device)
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
            losses.append(float(loss.detach()))
        preds = predict(model, val_paths, val_ids, 0, device)
        ap50 = evaluate(preds, val_gts, 0.3, ground_m, IOU, val_scale)["ap50"]
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_ap50=ap50))
        print(f"epoch {epoch}/{a.epochs}  loss {np.mean(losses):.3f}  val AP50 {ap50:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if ap50 > best_ap:
            best_ap = ap50
            torch.save(model.state_dict(), out_dir / "best.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    model = load_checkpoint(out_dir / "best.pt", a.backbone, a.imgsz, device)
    report = score_checkpoint(model, a.data_dir, a.imgsz, device, CONF_GRID, weights=f"runs/{a.name}/best.pt",
                              missing_labels=a.missing_labels, limit=a.limit)
    report["params_m"] = round(n_params, 1)
    report["train_seed"] = a.seed
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
