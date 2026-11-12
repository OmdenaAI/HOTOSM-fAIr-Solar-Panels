"""Bounded, cached HTTP requests and selective split-ZIP reads.

The download budget (default 180 MB) limits total transferred bytes so that
exploratory runs cannot accidentally pull full large datasets. Cached files on
disk do not count toward the budget on subsequent runs.

Byte-range requests are mandatory. The downloader raises RuntimeError rather
than falling back to whole-archive downloads.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
import urllib.request
import zlib
from pathlib import Path


class Download:
    """Bounded HTTP downloader with a simple file cache."""

    def __init__(self, root: str | Path, budget: int = 180_000_000):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget = budget
        self.transferred = 0

    def get(
        self,
        url: str,
        name: str | None = None,
        span: tuple[int, int] | None = None,
        limit: int = 60_000_000,
    ) -> bytes:
        """Fetch *url*, optionally restricted to byte range *span* = (start, end).

        Results are cached under *root* keyed by *name* (or a hash of url+span).
        Returns bytes; raises RuntimeError if the server refuses range requests
        or the budget is exceeded.
        """
        key = name or hashlib.sha256(f"{url}|{span}".encode()).hexdigest()
        path = self.root / key
        if path.exists():
            return path.read_bytes()
        if span:
            limit = span[1] - span[0] + 1
        if self.transferred + limit > self.budget:
            raise RuntimeError(
                "Download budget exceeded. Cached files in data/raw/ are reusable."
            )
        headers: dict[str, str] = {
            "User-Agent": "HOT-fAIr-SolarPanels/0.2",
            "Accept-Encoding": "identity",
        }
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=90) as r:
                    if span:
                        if r.status != 206 or not r.headers.get(
                            "Content-Range", ""
                        ).startswith(f"bytes {span[0]}-{span[1]}/"):
                            raise RuntimeError(
                                f"Server does not honor byte ranges: {url}"
                            )
                    data = r.read(limit + 1)
                    self.transferred += len(data)
                    if len(data) > limit:
                        raise RuntimeError(f"Response exceeded bounded request: {url}")
                    if span and len(data) != limit:
                        raise RuntimeError("Incomplete range response")
                path.write_bytes(data)
                return data
            except (OSError, TimeoutError) as exc:
                last_exc = exc
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise last_exc  # type: ignore[misc]

    def json(self, url: str, name: str) -> dict:
        """Fetch and parse JSON, caching by *name*."""
        return json.loads(self.get(url, name))


# Selective ZIP reader (supports split-volume archives via byte-range requests)
_EOCD_SIG = b"PK\x05\x06"
_CD_SIG = b"PK\x01\x02"
_LFH_SIG = b"PK\x03\x04"


def _le16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def _le32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


class SpansVolumes(ValueError):
    """A member's data runs across a volume boundary of a split archive (not read by byte range)."""


class RemoteZip:
    """Read individual members from a remote ZIP (or multi-volume PV03 set)
    without downloading the entire archive.

    *files* is the list of file metadata dicts from the Zenodo record for the
    relevant subset. Each dict must have at minimum ``size`` and
    ``links.self`` (Zenodo) or ``download_url`` (Figshare).
    """

    def __init__(self, download: Download, files: list[dict]):
        self.download = download
        # Locate the terminal .zip volume (contains EOCD and central directory).
        terminal = next(
            (f for f in files if f["key"].endswith(".zip")), files[0]
        )
        url = terminal["links"]["self"]
        size = terminal["size"]

        # Read EOCD (last 22 bytes, no ZIP comment assumed).
        eocd = download.get(url, span=(size - 22, size - 1))
        if eocd[:4] != _EOCD_SIG:
            raise ValueError("EOCD signature not found; archive may have a comment")
        cd_size = _le32(eocd, 12)
        cd_off = _le32(eocd, 16)
        n_entries = _le16(eocd, 10)

        # Read central directory.
        cd_data = download.get(url, span=(cd_off, cd_off + cd_size - 1))
        self.entries: dict[str, dict] = {}
        pos = 0
        for _ in range(n_entries):
            if cd_data[pos : pos + 4] != _CD_SIG:
                break
            fname_len = _le16(cd_data, pos + 28)
            extra_len = _le16(cd_data, pos + 30)
            comment_len = _le16(cd_data, pos + 32)
            fname = cd_data[pos + 46 : pos + 46 + fname_len].decode(
                "utf-8", errors="replace"
            )
            crc = _le32(cd_data, pos + 16)
            comp_size = _le32(cd_data, pos + 20)
            uncomp_size = _le32(cd_data, pos + 24)
            lfh_off = _le32(cd_data, pos + 42)
            comp_method = _le16(cd_data, pos + 10)
            disk = _le16(cd_data, pos + 34)          # volume holding the local header (0-based)
            self.entries[fname] = dict(
                disk=disk,
                crc=crc,
                comp_size=comp_size,
                uncomp_size=uncomp_size,
                lfh_off=lfh_off,
                comp_method=comp_method,
                url=url,
            )
            pos += 46 + fname_len + extra_len + comment_len

        # Build per-volume URL map for split archives.
        self._vol_urls: dict[str, str] = {terminal["key"]: url}
        for f in files:
            self._vol_urls[f["key"]] = f["links"]["self"]
        # Volumes in order: PVxx.z01, .z02, ... then the terminal .zip (disk numbers are 0-based).
        ordered = sorted((f for f in files if not f["key"].endswith(".zip")), key=lambda f: f["key"]) + [terminal]
        self._volumes = [(f["links"]["self"], f["size"]) for f in ordered]
        for e in self.entries.values():
            if e["disk"] < len(self._volumes):
                e["url"] = self._volumes[e["disk"]][0]
            e["vol_size"] = self._volumes[min(e["disk"], len(self._volumes) - 1)][1]

    def member(self, name: str) -> bytes:
        """Decompress and return the bytes of *name*."""
        e = self.entries.get(name)
        if e is None:
            raise KeyError(f"Member not found in ZIP: {name}")
        # Read local file header to get actual data offset.
        lfh = self.download.get(e["url"], span=(e["lfh_off"], e["lfh_off"] + 29))
        if lfh[:4] != _LFH_SIG:
            raise ValueError(f"LFH signature missing for {name}")
        lfh_fname_len = _le16(lfh, 26)
        lfh_extra_len = _le16(lfh, 28)
        data_start = e["lfh_off"] + 30 + lfh_fname_len + lfh_extra_len
        data_end = data_start + e["comp_size"] - 1
        if data_end >= e["vol_size"]:
            raise SpansVolumes(f"{name} continues into the next volume")
        raw = self.download.get(e["url"], span=(data_start, data_end))
        if e["comp_method"] == 0:
            data = raw
        elif e["comp_method"] == 8:
            data = zlib.decompress(raw, -15)
        else:
            raise ValueError(f"Unsupported compression method {e['comp_method']}")
        if zlib.crc32(data) & 0xFFFFFFFF != e["crc"]:
            raise ValueError(f"CRC mismatch for {name}")
        return data
