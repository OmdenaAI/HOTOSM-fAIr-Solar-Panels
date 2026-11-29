"""Spatially grouped splits for the adaptation protocol (100 train / 20 val / 30 test).

Kshitij's advice (7 Oct biweekly): hand-label about 100 tiles in an area the base model has
never seen, fine-tune on 100, tune on 20, test on 30. Tiles that touch each other share
rooftops, so whole spatial blocks go to one split (block = tile coords // block size).
Sample-efficiency subsets are nested prefixes of one fixed permutation, so the 10% set is
contained in the 25% set, which is contained in the full set.
"""
from __future__ import annotations

import random
from collections import defaultdict


def parse_tile_id(tile_id: str) -> tuple[int, int, int]:
    """'OAM-971458-998947-21' (optionally prefixed) -> (x, y, z)."""
    parts = tile_id.split("OAM-")[-1].split("-")
    return int(parts[0]), int(parts[1]), int(parts[2])


def split_blocks(tile_ids: list[str], counts: dict[str, int], block: int = 4, seed: int = 0) -> dict[str, list[str]]:
    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    for t in tile_ids:
        x, y, _ = parse_tile_id(t)
        groups[(x // block, y // block)].append(t)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    out: dict[str, list[str]] = {k: [] for k in counts}
    for key in keys:
        # give the block to the split furthest from its target (relative deficit)
        name = max(counts, key=lambda k: (counts[k] - len(out[k])) / counts[k])
        out[name] += groups[key]
    return out


def has_block_leak(splits: dict[str, list[str]], block: int = 4) -> bool:
    seen: dict[tuple[int, int], str] = {}
    for name, ids in splits.items():
        for t in ids:
            x, y, _ = parse_tile_id(t)
            if seen.setdefault((x // block, y // block), name) != name:
                return True
    return False


def nested_fractions(train_ids: list[str], fractions=(0.1, 0.25, 1.0), seed: int = 0) -> dict[float, list[str]]:
    order = sorted(train_ids)
    random.Random(seed).shuffle(order)
    return {f: order[: max(1, round(len(order) * f))] for f in fractions}
