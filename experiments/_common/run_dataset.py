"""Build one evidence folder: source.yml, sample_metadata.json, overlay.png, roundtrip.json.

    python experiments/_common/run_dataset.py kakuma_aerial     (run from the repo root)

Reads only files already on disk under data/raw (see source.yml for where they came from).
The acceptance note (ACCEPTANCE_NOTE.md) is written by hand from these outputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import evidence_lib as ev  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
EXP = REPO / "experiments"
N_OVERLAY = 3
N_STATS = 60  # evenly spaced files used for the statistics


def spread(items, n):
    step = max(1, len(items) // n)
    return items[::step][:n]


def mask_stats(mask, gsd):
    n, _, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    areas_px = st[1:, cv2.CC_STAT_AREA]
    out = {"components": int(n - 1), "label_pixel_share": round(float((mask > 0).mean()), 5)}
    if gsd and len(areas_px):
        m2 = areas_px * gsd * gsd
        out.update(median_component_m2=round(float(np.median(m2)), 3), share_under_10m2=round(float((m2 < 10).mean()), 3))
    return out


# ---- dataset adapters: return (list of image paths, function image_path -> binary mask) -------------------------
def kakuma():
    imgs = sorted((RAW / "kakuma" / "images").glob("*.tif"))

    def mask(p):
        with rasterio.open(RAW / "kakuma" / "masks" / p.name) as d:
            return (d.read(1) == 3).astype(np.uint8)  # 0 bg, 2 building, 3 solar

    return imgs, mask


def pv01():
    imgs = sorted(p for p in (RAW / "PV01").glob("*.bmp") if not p.stem.endswith("_label"))
    return imgs, lambda p: (np.array(Image.open(p.with_name(p.stem + "_label.bmp"))) > 0).astype(np.uint8)


def bdappv():
    imgs = sorted((RAW / "bdappv_ign" / "images").glob("*.png"))
    return imgs, lambda p: (np.array(Image.open(RAW / "bdappv_ign" / "masks" / p.name).convert("L")) > 127).astype(np.uint8)


SOURCES = {
    "kakuma_aerial": dict(
        adapter=kakuma, title="KakumaAerial v1.0.0, chipped building+solar segmentation (Kakuma/Kalobeyei, Kenya)",
        url="https://zenodo.org/records/14607339/files/chipped_segmentation-background-building-solar.zip",
        record="https://doi.org/10.5281/zenodo.14607339",
        licence="CC-BY-4.0 (Zenodo record). Labels partly OSM-derived (ODbL); OAM imagery scenes carry their own licences, not in the record",
        archive=RAW / "kakuma_zip" / "chipped_building_solar.zip", archive_md5="d7536a1e6ca1beb237193fe097fbee3d", archive_remote_name="chipped_segmentation-background-building-solar.zip",
        label_unit="panel-level mask (class 3 = solar)", gsd_published=None,
        redistribute_imagery="unverified (OAM per-scene licence)"),
    "jiang_pv01": dict(
        adapter=pv01, title="Jiang et al. multi-resolution PV dataset, PV01 (0.10 m aerial)",
        url="https://zenodo.org/records/5171712/files/PV01.zip", record="https://doi.org/10.5281/zenodo.5171712",
        licence="CC-BY-4.0 (read from the Zenodo API metadata, record 5171712). Underlying aerial-imagery rights not stated",
        archive=RAW / "pv01_full_zip" / "PV01.zip", archive_md5="c4a02b4a2cc6364284bc8610f46539c8", archive_remote_name="PV01.zip",
        label_unit="binary mask BMP (non-zero = PV)", gsd_published=0.10,
        redistribute_imagery="as published under CC-BY-4.0; imagery rights not separately stated"),
    "bdappv_ign": dict(
        adapter=bdappv, title="BDAPPV, IGN subset (France)",
        url="https://zenodo.org/records/7358126/files/bdappv.zip", record="https://doi.org/10.5281/zenodo.7358126",
        licence="Zenodo record: CC-BY-4.0 (read from the API). IGN imagery subset: Licence Ouverte 2.0; Google subset excluded (Google terms)",
        archive=None, archive_md5="45f99b4964b0e0e756c7d25c2ae52740", archive_remote_name="bdappv.zip", label_unit="binary mask PNG (threshold > 127)", gsd_published=0.20,
        redistribute_imagery="confirm IGN Open Licence 2.0 terms against the record before committing imagery"),
}


def main(name):
    cfg = SOURCES[name]
    out = EXP / name
    out.mkdir(parents=True, exist_ok=True)
    imgs, get_mask = cfg["adapter"]()
    stat_files = spread(imgs, N_STATS)

    scored = sorted(((int(get_mask(p).sum()), p) for p in stat_files), key=lambda t: -t[0])
    picks = [p for s, p in scored if s > 0][:N_OVERLAY]

    per_file, samples, aligns = [], [], []
    for p in stat_files:
        _, info = ev.read_image(p)
        gsd = (info["gsd_m"] or [None])[0] or cfg["gsd_published"]
        per_file.append(dict(info, **mask_stats(get_mask(p), gsd)))
    for p in picks:
        rgb, _ = ev.read_image(p)
        m = get_mask(p)
        a = ev.alignment_check(rgb, m)
        aligns.append(dict(file=p.name, **a))
        samples.append((rgb, m, f"{p.name}\nlabel px {int(m.sum())}, best edge shift {a['best_shift_px']} px"))
    size = ev.overlay_montage(samples, out / "overlay.png", f"{name}: real image + real labels (yellow outline)")

    rt = ev.roundtrip_check(picks[0], get_mask(picks[0])) if picks else {"testable": False, "reason": "no labelled sample"}
    rt["file"] = picks[0].name if picks else None
    ev.write_json(out / "roundtrip.json", rt)

    georef = [f for f in per_file if f["georeferenced"]]
    comp_m2 = [f["median_component_m2"] for f in per_file if "median_component_m2" in f]
    meta = {
        "dataset": name, "label_unit": cfg["label_unit"], "files_in_local_folder": len(imgs), "files_profiled": len(per_file),
        "georeferenced_files_profiled": len(georef),
        "crs_values": sorted({f["crs"] for f in georef}),
        "gsd_m_range_from_affine": [min(f["gsd_m"][0] for f in georef), max(f["gsd_m"][0] for f in georef)] if georef else None,
        "gsd_published_m": cfg["gsd_published"],
        "image_size_px": sorted({tuple(f["size_px"]) for f in per_file}),
        "bands": sorted({f["bands"] for f in per_file}), "dtype": sorted({f["dtype"] for f in per_file}),
        "label_components_total": sum(f["components"] for f in per_file),
        "median_of_per_file_median_component_m2": float(np.median(comp_m2)) if comp_m2 else None,
        "overlay_files": [p.name for p in picks], "overlay_bytes": size, "alignment_check": aligns,
        "alignment_method": "label-edge pixels shifted -8..+8 px in x and y; best_shift_px is the shift with the strongest image gradient under the edge ([0,0] = labels sit on image edges)",
        "per_file": per_file,
    }
    ev.write_json(out / "sample_metadata.json", meta)

    src = {
        "dataset": cfg["title"], "url": cfg["url"], "record": cfg["record"], "licence": cfg["licence"],
        "redistribute_imagery": cfg["redistribute_imagery"],
        "sha256": {"overlay_source_files": {p.name: ev.sha256(p) for p in picks}},
        "download_date": {p.name: ev.file_date(p) for p in picks},
        "download_date_note": "file modification time of the local copy in data/raw; the original download log was not kept",
        "local_path": "data/raw (see experiments/_common/run_dataset.py)",
    }
    archive = cfg["archive"]
    remote = {"file": cfg["archive_remote_name"], "md5_published_by_zenodo": cfg["archive_md5"]} if cfg.get("archive_md5") else None
    if archive and Path(archive).exists():
        src["sha256"]["archive"] = {Path(archive).name: ev.sha256(Path(archive))}
        md5 = ev.md5(Path(archive))
        remote["md5_local"] = md5
        remote["md5_matches"] = md5 == cfg["archive_md5"]
        remote["local_file_name"] = Path(archive).name
    elif remote:
        remote["md5_local"] = None
        remote["note"] = "archive not kept locally; only the sampled files are hashed above, so the sample cannot be tied to the archive checksum"
    if remote:
        src["archive_check"] = remote
    ev.write_source_yml(out / "source.yml", src)
    print(name, "| overlay bytes", size, "| roundtrip:", {k: v for k, v in rt.items() if k != "file"}, "| align:", [a["best_shift_px"] for a in aligns])


if __name__ == "__main__":
    main(sys.argv[1])
