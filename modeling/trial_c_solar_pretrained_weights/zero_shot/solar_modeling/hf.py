"""Light client for hotosm/fAIr-guru-td-solar through the Hugging Face datasets-server.

Uses the `filter` endpoint to list tiles that contain solar features (about 1-3% of rows)
and the `rows` endpoint to sample empty tiles, so no 3.4 GB parquet download is needed.
Image URLs returned by the server are short-lived signed links; fetch them immediately.
"""
from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request

DATASET = "hotosm/fAIr-guru-td-solar"
BASE = "https://datasets-server.huggingface.co"
UA = {"User-Agent": "HOT-fAIr-SolarPanels/0.3"}


def _open(url: str, timeout: int = 120) -> bytes:
    for attempt in range(7):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 6:
                raise
            time.sleep(4 * 2**attempt)
        except (TimeoutError, urllib.error.URLError):
            if attempt == 6:
                raise
            time.sleep(4 * 2**attempt)
    raise RuntimeError("unreachable")


def get_json(url: str) -> dict:
    return json.loads(_open(url))


def get_bytes(url: str) -> bytes:
    return _open(url)


def scan_rows(split: str, start: int = 0, page: int = 100, pause: float = 0.1):
    """Yield every row of a split in order through the `rows` endpoint (reliable; `filter` is not)."""
    total = split_size(split)
    for off in range(start, total, page):
        for r in get_json(f"{BASE}/rows?dataset={DATASET}&config=default&split={split}&offset={off}&length={min(page, total - off)}")["rows"]:
            yield r["row"]
        time.sleep(pause)


def positive_rows(split: str, max_n: int | None = None, page: int = 100):
    """Yield rows with at least one solar feature (server-side filter)."""
    where = urllib.parse.quote('"num_features">0')
    offset, total = 0, None
    while total is None or offset < total:
        url = f"{BASE}/filter?dataset={DATASET}&config=default&split={split}&where={where}&offset={offset}&length={page}"
        d = get_json(url)
        total = d["num_rows_total"]
        if not d["rows"]:
            break
        for r in d["rows"]:
            yield r["row"]
            offset += 1
            if max_n and offset >= max_n:
                return


def positive_count(split: str) -> int:
    where = urllib.parse.quote('"num_features">0')
    return get_json(f"{BASE}/filter?dataset={DATASET}&config=default&split={split}&where={where}&offset=0&length=1")["num_rows_total"]


def split_size(split: str) -> int:
    return get_json(f"{BASE}/rows?dataset={DATASET}&config=default&split={split}&offset=0&length=1")["num_rows_total"]


def negative_rows(split: str, n: int, seed: int = 0, page: int = 100):
    """Yield about n rows without features from random blocks of the split."""
    total = split_size(split)
    rng = random.Random(seed)
    got = 0
    for off in rng.sample(range(0, total - page), min(total // page - 1, max(20, 4 * n // page))):
        for r in get_json(f"{BASE}/rows?dataset={DATASET}&config=default&split={split}&offset={off}&length={page}")["rows"]:
            if r["row"]["num_features"] == 0:
                yield r["row"]
                got += 1
                if got >= n:
                    return
        time.sleep(0.2)
