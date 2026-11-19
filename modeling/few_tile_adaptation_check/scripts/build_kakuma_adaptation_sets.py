"""Build the Kakuma few-tile adaptation sets from the Kakuma tiles that the pretraining set held out.

    python scripts/build_kakuma_adaptation_sets.py --source <pretrain set A folder> --out data/kakuma_adapt

The pretraining set (trial D, `build_pretrain_set.py`) keeps whole Kakuma/Kalobeyei source tiles out of its training split. Those held-out
tiles (`kakuma__*` files in `<source>/images/val`, panels merged at 0.5 m into group boxes, tiles without panels at about 1:1) are the new
area here: the pretrained weights never trained on them, so a pretrained start and a COCO start can be compared on the same few tiles.

Three splits are written, `s0`, `s1`, `s2`. In each, whole source tiles go to train, val or test, so chips of one source tile never sit on both sides of a split (source tiles next to each other can),
and the test tiles differ from split to split. Each split has `images|labels/{train,val,test}`, `dataset.yaml` (train and val) and a
`manifest.json` in the layout the evaluator checks (`splits.<name>.positives|negatives|boxes`).
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import shutil
from pathlib import Path

LIMITS = dict(train_min=140, val_min=30, val_pos_min=15, test_min=50, test_pos_min=30)


def read_groups(source: Path) -> dict[str, list[tuple[Path, Path, int]]]:
    groups: dict[str, list] = {}
    images = sorted((source / "images" / "val").glob("kakuma__*.png"))
    if not images:
        raise SystemExit(f"no kakuma__*.png tiles in {source / 'images' / 'val'}: pass the folder of pretrain set A (built by first_pass/build_pretrain_set.py)")
    for img in images:
        label = source / "labels" / "val" / f"{img.stem}.txt"
        if not label.is_file():
            raise SystemExit(f"label file missing for {img.name}")
        boxes = sum(1 for line in label.read_text().split("\n") if line.strip())
        groups.setdefault(re.sub(r"_chip_\d+$", "", img.stem[len("kakuma__"):]), []).append((img, label, boxes))
    return groups


def feasible(groups, test, val) -> bool:
    def tot(names):
        tiles = [t for n in names for t in groups[n]]
        return len(tiles), sum(1 for t in tiles if t[2])

    train = [n for n in groups if n not in test and n not in val]
    (nt, _), (nv, pv), (ns, ps) = tot(train), tot(val), tot(test)
    return (nt >= LIMITS["train_min"] and nv >= LIMITS["val_min"] and pv >= LIMITS["val_pos_min"]
            and ns >= LIMITS["test_min"] and ps >= LIMITS["test_pos_min"])


def choose(groups, n_splits: int, seed: int):
    names = sorted(groups)
    options = [(t, v) for t in itertools.combinations(names, 3)
               for v in itertools.combinations([n for n in names if n not in t], 2) if feasible(groups, t, v)]
    random.Random(seed).shuffle(options)
    chosen, used_test = [], set()
    for t, v in options:
        if not used_test & set(t):  # disjoint test tiles between splits
            chosen.append((t, v))
            used_test |= set(t)
        if len(chosen) == n_splits:
            return chosen
    raise SystemExit("could not find enough splits with disjoint test tiles; relax LIMITS")


def write_split(groups, out: Path, test, val) -> dict:
    if out.exists():
        shutil.rmtree(out)
    manifest = dict(source="kakuma tiles held out of the pretraining set, panels merged at 0.5 m", tile_px=256, splits={}, groups={})
    for split, names in (("train", [n for n in groups if n not in test and n not in val]), ("val", list(val)), ("test", list(test))):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        tiles = [t for n in names for t in groups[n]]
        for img, label, _ in tiles:
            shutil.copy2(img, out / "images" / split / img.name)
            shutil.copy2(label, out / "labels" / split / label.name)
        pos = sum(1 for t in tiles if t[2])
        manifest["splits"][split] = dict(positives=pos, negatives=len(tiles) - pos, boxes=sum(t[2] for t in tiles))
        manifest["groups"][split] = sorted(names)
    (out / "dataset.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest["splits"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="pretraining set A folder (images/val holds the held-out kakuma__ tiles)")
    ap.add_argument("--out", type=Path, default=Path("data/kakuma_adapt"))
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    groups = read_groups(a.source)
    print(f"{sum(len(v) for v in groups.values())} tiles in {len(groups)} source tiles")
    for k, (test, val) in enumerate(choose(groups, a.splits, a.seed)):
        print(f"s{k}: test {list(test)}, val {list(val)}", write_split(groups, a.out / f"s{k}", test, val))


if __name__ == "__main__":
    main()
