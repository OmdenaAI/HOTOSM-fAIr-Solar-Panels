# Acceptance note: Jiang PV01

**Verdict: ACCEPTED** for training and size/look comparison. Licence confirmed (CC-BY-4.0), checksum matches, overlays aligned. The georeferencing round-trip is impossible because the files have no affine; the reason is recorded, and it limits use (no georeferenced-output tests) rather than blocking acceptance.

Evidence: `source.yml`, `sample_metadata.json`, `roundtrip.json`, `overlay.png`. Rebuild: `python experiments/_common/run_dataset.py jiang_pv01` from the repo root.

## What was checked

| Check | Result |
|---|---|
| Source and integrity | Zenodo 5171712, `PV01.zip`; local MD5 matches the published `c4a02b4a...` |
| Licence | **CC-BY-4.0**, read from the Zenodo API. This closes the catalog's "exact identifier check" caveat. Imagery rights underneath are not stated |
| Georeferencing | None. All 45 images are BMP with no CRS and identity affine |
| Round-trip | **Not testable**: no CRS and no affine, so pixel to ground is undefined. Reason recorded in `roundtrip.json` |
| Overlay | 3 real tiles with real masks; outlines follow the panel rows and roof edges. Best edge shift 0-3 px |
| Labels | Binary mask BMP (non-zero = PV). 64 components across 45 images; median component about 16.6 m2 using the published 0.10 m GSD |
| Image format | 256x256, 3 bands, uint8; GSD is the published 0.10 m, not measured |

## Limitations (not blockers)

1. No affine: georeferenced round-trip must be tested on another dataset (Kakuma, Freetown).
2. GSD is published, not measured. Treat object sizes as approximate.
3. Aerial-imagery rights not separately stated in the record.

## Limits of this evidence

All 45 local files profiled. Masks are semantic; instance boundaries between touching arrays are not recoverable.
