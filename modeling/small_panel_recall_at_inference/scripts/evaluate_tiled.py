"""Does tiled, upsampled inference lift recall on small panels? Plain run against crop-and-upsample variants, same benchmark.

    python scripts/evaluate_tiled.py --weights weights/yolo11s_coco_seed0_320_best.pt --data-dir data/yolo_freetown
    python scripts/evaluate_tiled.py --summarize

The packaged YOLO11s takes a 256 px tile at 320 px (a 1.25 x enlargement). Panels under 16 px are 1 to 20 px wide on the
tile, so a cheap inference-time change is to enlarge them further: cut the tile into crops, let the model see each crop at
320 px, map the boxes back to tile pixels and merge them with NMS over the whole tile (a panel cut by a crop border gives two
partial boxes that NMS cannot join; the cost of that shows in the recall of large boxes).

Arms (all use the same weights; nothing is retrained):
  plain               the tile at 320 px (what the package does)
  tiled               four 128 px crops (at 0 and 128), each scaled to 320 px (2.5 x), boxes merged        <- the task as specified
  tiled_plus_full     the four crops plus the plain pass, merged: large panels come from the plain pass
  overlap_plus_full   four 160 px crops (at 0 and 96, 64 px overlap, scaled 2 x) plus the plain pass, merged

Scoring follows EVALUATION_PROTOCOL.md for every arm separately: every image of a split is scored and the counts are checked against
manifest.json; the confidence is chosen on validation at native zoom (the score scale of each arm differs) and applied unchanged to
test and to every degraded zoom; validation is scored at every zoom like test; recall by size, false boxes per km2 (empty tiles) and
the rest of `solar_modeling.metrics.evaluate` are stored. Latency is the median and 95th percentile CPU time per chip for one
chip at a time, measured here with PyTorch on a mix of 75% panel tiles and 25% empty tiles.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_yolo import TILE, checkpoint_imgsz, degrade, read_split, resolve_imgsz  # noqa: E402
from solar_modeling.metrics import best_f1_conf, evaluate  # noqa: E402

ARMS = ("plain", "tiled", "tiled_plus_full", "overlap_plus_full")
QUAD = dict(crop=128, stride=128)  # four non-overlapping crops
OVERLAP = dict(crop=160, stride=96)  # four crops with a 64 px overlap
LABELS = {"plain": "plain, 320 px", "tiled": "4 crops of 128 px", "tiled_plus_full": "4 crops of 128 px + plain pass",
          "overlap_plus_full": "4 crops of 160 px (overlap) + plain pass"}


def crop_origins(crop: int, stride: int) -> list[tuple[int, int]]:
    xs = list(range(0, TILE - crop + 1, stride))
    return [(x, y) for y in xs for x in xs]


def merge(boxes: list[tuple[tuple[float, float, float, float], float]], iou: float):
    """Non-maximum suppression over all boxes of one tile (single class)."""
    if len(boxes) < 2:
        return boxes
    import torch
    b = torch.tensor([x[0] for x in boxes], dtype=torch.float32)
    s = torch.tensor([x[1] for x in boxes], dtype=torch.float32)
    import torchvision

    keep = torchvision.ops.nms(b, s, iou).tolist()
    return [boxes[i] for i in keep]


def to_boxes(result, dx: float = 0.0, dy: float = 0.0):
    return [((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy), float(c)) for b, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]


def predict_arms(model, paths: dict[str, Path], ids: list[str], shift: int, imgsz: int, nms_iou: float, device, batch: int = 16):
    """Predictions of every arm for the given tiles: {arm: {tile: [(box, score)]}}."""
    from PIL import Image

    out = {arm: {} for arm in ARMS}
    origins = {"quad": crop_origins(**QUAD), "overlap": crop_origins(**OVERLAP)}
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        tiles = [degrade(Image.open(paths[t]).convert("RGB"), shift) for t in chunk]
        full = model.predict(tiles, imgsz=imgsz, conf=0.001, iou=nms_iou, verbose=False, device=device)
        crops = {}
        for name, cfg in (("quad", QUAD), ("overlap", OVERLAP)):
            imgs = [tile.crop((x, y, x + cfg["crop"], y + cfg["crop"])) for tile in tiles for x, y in origins[name]]
            res = model.predict(imgs, imgsz=imgsz, conf=0.001, iou=nms_iou, verbose=False, device=device)
            per = len(origins[name])
            crops[name] = [[b for k, (x, y) in enumerate(origins[name]) for b in to_boxes(res[j * per + k], x, y)] for j in range(len(tiles))]
        for j, t in enumerate(chunk):
            plain = to_boxes(full[j])
            out["plain"][t] = plain
            out["tiled"][t] = merge(crops["quad"][j], nms_iou)
            out["tiled_plus_full"][t] = merge(crops["quad"][j] + plain, nms_iou)
            out["overlap_plus_full"][t] = merge(crops["overlap"][j] + plain, nms_iou)
    return out


def one_chip(model, tile, arm: str, imgsz: int, nms_iou: float) -> None:
    """The work of one arm on one chip on the CPU: plain pass and/or crop batch, then the merge."""
    boxes = []
    if arm != "tiled":
        boxes += to_boxes(model.predict(tile, imgsz=imgsz, conf=0.001, iou=nms_iou, verbose=False, device="cpu")[0])
    cfg = {"tiled": QUAD, "tiled_plus_full": QUAD, "overlap_plus_full": OVERLAP}.get(arm)
    if cfg:
        org = crop_origins(**cfg)
        res = model.predict([tile.crop((x, y, x + cfg["crop"], y + cfg["crop"])) for x, y in org], imgsz=imgsz, conf=0.001, iou=nms_iou,
                            verbose=False, device="cpu")
        for (x, y), r in zip(org, res):
            boxes += to_boxes(r, x, y)
        merge(boxes, nms_iou)


def latency(model, paths: dict[str, Path], gts: dict, imgsz: int, nms_iou: float, n: int) -> dict:
    """CPU time per chip, one chip at a time, over a mix of 75% panel tiles and 25% empty tiles (not the test mix of about 40% panel tiles).

    Every arm is warmed up on the first chips before timing; read, crop, predict and merge are all inside the timed work.
    """
    from PIL import Image

    pos = [t for t in sorted(gts) if gts[t]]
    neg = [t for t in sorted(gts) if not gts[t]]
    pick = pos[:: max(1, len(pos) // (n * 3 // 4))][: n * 3 // 4] + neg[:: max(1, len(neg) // (n // 4))][: n // 4]
    for t in pick[:3]:  # warm-up of every arm (first calls load code and allocate)
        for arm in ARMS:
            one_chip(model, Image.open(paths[t]).convert("RGB"), arm, imgsz, nms_iou)
    times = {arm: [] for arm in ARMS}
    for i, t in enumerate(pick):
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):  # alternate the order so no arm always runs first
            t0 = time.perf_counter()
            one_chip(model, Image.open(paths[t]).convert("RGB"), arm, imgsz, nms_iou)
            times[arm].append(time.perf_counter() - t0)
    out = {}
    base = statistics.median(times["plain"])
    for arm, v in times.items():
        out[arm] = dict(median_ms=round(1000 * statistics.median(v), 1), p95_ms=round(1000 * sorted(v)[int(0.95 * (len(v) - 1))], 1),
                        times_plain=round(statistics.median(v) / base, 2))
    out["chips"] = len(pick)
    return out


def run(a) -> None:
    import torch
    import yaml
    from ultralytics import YOLO

    if not a.weights.is_file():
        raise SystemExit(f"{a.weights} not found: place the checkpoint there (see the README)")
    if a.out.exists() and not a.force:
        raise SystemExit(f"{a.out} exists: pass --force to overwrite it or choose another --out")
    if 0 < a.latency_chips < 4:
        raise SystemExit("--latency-chips needs at least 4 (or 0 to skip the measurement)")
    ev = yaml.safe_load((ROOT / "configs" / "yolo11s_baseline.yaml").read_text(encoding="utf-8"))["eval"]
    manifest_path = a.data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"{a.data_dir} holds no manifest.json: stage the converted Freetown dataset first (see the README)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "tile_ground_m" not in manifest or not {"val", "test"} <= set(manifest.get("splits", {})):
        raise SystemExit(f"{manifest_path} lacks tile_ground_m or the val and test splits: restage the dataset")
    sets, counts = {}, {}
    for split in ("val", "test"):
        gts, paths, counts[split] = read_split(a.data_dir, split, manifest, a.missing_labels)
        sets[split] = dict(gts=gts, paths=paths, ids=sorted(gts), scale=manifest["splits"][split].get("neg_scale", 1.0))
    model = YOLO(str(a.weights))
    trained = checkpoint_imgsz(model)
    imgsz, source = resolve_imgsz(a.imgsz, trained)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"input size {imgsz} px ({source}), device {device}", flush=True)
    ground_m = manifest["tile_ground_m"]

    preds = {s: {shift: predict_arms(model, sets[s]["paths"], sets[s]["ids"], shift, imgsz, ev["nms_iou"], device) for shift in ev["zoom_shifts"]}
             for s in ("val", "test")}
    report = dict(weights=a.weights.name, data=a.data_dir.name, imgsz=imgsz, imgsz_source=source, train_imgsz=trained, missing_labels=a.missing_labels, splits=counts, merge_nms_iou=ev["nms_iou"],
                  crops=dict(quad=QUAD, overlap=OVERLAP), arms={})
    for arm in ARMS:
        val0 = preds["val"][0][arm]
        chosen = best_f1_conf(val0, sets["val"]["gts"], ev["conf_grid"], ev["iou"], sets["val"]["scale"])
        entry = report["arms"][arm] = dict(conf_chosen_on_val=chosen["conf"], val_at_native=chosen, val={}, test={})
        for s in ("val", "test"):
            for shift in ev["zoom_shifts"]:
                r = entry[s][f"z{21 - shift}"] = evaluate(preds[s][shift][arm], sets[s]["gts"], chosen["conf"], ground_m, ev["iou"], sets[s]["scale"])
        t = entry["test"]["z21"]
        print(f"{arm:18s} conf {chosen['conf']}: test z21 AP50 {t['ap50']:.3f}  R {t['at_conf']['recall']:.3f}  F1 {t['at_conf']['f1']:.3f}  "
              f"R<16 {t['recall_by_size']['<16px']['recall']:.2f}  FP/km2 {t['negatives']['fp_per_km2']:.1f}", flush=True)
    if a.latency_chips:
        report["latency_cpu"] = latency(model, sets["test"]["paths"], sets["test"]["gts"], imgsz, ev["nms_iou"], a.latency_chips)
        print({k: v for k, v in report["latency_cpu"].items()}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


def summarize(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"{path} not found: run the evaluation first (see the README)")
    r = json.loads(path.read_text(encoding="utf-8"))

    def row(arm, split, z="z21"):
        x = r["arms"][arm][split][z]
        c, rs = x["at_conf"], x["recall_by_size"]
        return (f"| {LABELS[arm]} | {r['arms'][arm]['conf_chosen_on_val']} | {x['ap50']:.3f} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.3f} | "
                f"{rs['<16px']['recall']:.2f} | {rs['16-32px']['recall']:.2f} | {rs['>32px']['recall']:.2f} | {x['negatives']['fp_per_km2']:.1f} |")

    head = "| Arm | conf | AP50 | P | R | F1 | R <16 px | R 16-32 px | R >32 px | false boxes per km2 |\n|---|---|---|---|---|---|---|---|---|---|"
    for split in ("val", "test"):
        print(f"\n### {split}, zoom 21\n\n{head}")
        for arm in r["arms"]:
            print(row(arm, split))
    print("\n### AP50 and F1 by zoom (test)\n\n| Arm | " + " | ".join(f"{z} AP50 | {z} F1" for z in ("z21", "z20", "z19", "z18")) + " |\n|---|" + "---|" * 8)
    for arm in r["arms"]:
        print(f"| {LABELS[arm]} | " + " | ".join(f"{r['arms'][arm]['test'][z]['ap50']:.3f} | {r['arms'][arm]['test'][z]['at_conf']['f1']:.3f}" for z in ("z21", "z20", "z19", "z18")) + " |")
    if "latency_cpu" in r:
        lat = r["latency_cpu"]
        print(f"\n### CPU latency per chip ({lat['chips']} chips)\n\n| Arm | median ms | p95 ms | times plain |\n|---|---|---|---|")
        for arm in r["arms"]:
            print(f"| {LABELS[arm]} | {lat[arm]['median_ms']} | {lat[arm]['p95_ms']} | {lat[arm]['times_plain']} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "yolo11s_coco_seed0_320_best.pt")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "yolo_freetown")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "eval_tiled_inference.json")
    ap.add_argument("--imgsz", type=int, default=None, help="inference size; defaults to the training size stored in the checkpoint")
    ap.add_argument("--missing-labels", choices=("error", "negative"), default="error")
    ap.add_argument("--latency-chips", type=int, default=100, help="chips for the CPU latency measurement (0 skips it)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing report")
    ap.add_argument("--summarize", action="store_true", help="print the tables of an existing report")
    a = ap.parse_args()
    summarize(a.out) if a.summarize else run(a)


if __name__ == "__main__":
    main()
