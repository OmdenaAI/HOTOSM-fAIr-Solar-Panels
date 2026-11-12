"""Inspect hotosm/fAIr-guru-td-solar through the Hugging Face datasets-server (no parquet download).

Samples random 100-row blocks from each split and reports: share of tiles with features,
feature types, class counts, tile-coordinate ranges per split, and how close test/val
tiles sit to sampled train tiles. That last number is a leakage signal: if splits are
random per tile, neighbouring tiles of one rooftop land in both train and test.

    python scripts/hf_inspect.py --blocks 25 --out reports/hf_inspect.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

DATASET = "hotosm/fAIr-guru-td-solar"
API = "https://datasets-server.huggingface.co/rows?dataset=" + DATASET + "&config=default&split={split}&offset={offset}&length={length}"


def get(url: str) -> dict:
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HOT-fAIr-SolarPanels/0.3"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503) or attempt == 5:
                raise
            time.sleep(4 * 2**attempt)
    raise RuntimeError("unreachable")


def sample_split(split: str, blocks: int, seed: int) -> tuple[int, list[dict]]:
    total = get(API.format(split=split, offset=0, length=1))["num_rows_total"]
    rng = random.Random(seed)
    rows = []
    for off in sorted(rng.sample(range(0, total - 100), blocks)):
        for r in get(API.format(split=split, offset=off, length=100))["rows"]:
            row = r["row"]
            row.pop("image", None)
            row.pop("mask", None)
            rows.append(row)
        time.sleep(0.3)
    return total, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=25)
    ap.add_argument("--out", type=Path, default=Path("reports/hf_inspect.json"))
    a = ap.parse_args()
    out: dict = {"dataset": DATASET, "splits": {}}
    coords: dict[str, list[tuple[int, int]]] = {}
    for split in ("train", "validation", "test"):
        total, rows = sample_split(split, a.blocks, seed=0)
        pos = [r for r in rows if r["num_features"] > 0]
        xs, ys = [r["tile_x"] for r in rows], [r["tile_y"] for r in rows]
        coords[split] = list(zip(xs, ys))
        out["splits"][split] = dict(
            rows_total=total, rows_sampled=len(rows), positive_share=round(len(pos) / len(rows), 4),
            feature_types=dict(Counter(r["feature_type"] for r in rows)),
            class_counts=dict(Counter(r["class_counts"] for r in pos).most_common(6)),
            features_per_positive_tile=round(sum(r["num_features"] for r in pos) / max(1, len(pos)), 2),
            tile_x_range=[min(xs), max(xs)], tile_y_range=[min(ys), max(ys)],
            projects=dict(Counter(r["project_id"] for r in rows)), zooms=dict(Counter(r["tile_z"] for r in rows)),
            imagery_urls=sorted({r["imagery_url"] for r in rows}),
        )
    train = set(coords["train"])
    for split in ("validation", "test"):
        near = 0
        for x, y in coords[split]:
            if any((x + dx, y + dy) in train for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                near += 1
        out["splits"][split]["share_with_sampled_train_tile_within_1"] = round(near / len(coords[split]), 4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
