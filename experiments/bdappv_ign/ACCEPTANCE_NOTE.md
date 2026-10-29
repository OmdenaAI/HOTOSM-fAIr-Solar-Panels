# Acceptance note: BDAPPV, IGN subset

**Verdict: CONDITIONAL.** The blockers are label-boundary precision (edge check inconclusive on 2 of 3 overlays), the checksum gap, and the IGN-only restriction. The missing affine is recorded but is not the reason.

Evidence: `source.yml`, `sample_metadata.json`, `roundtrip.json`, `overlay.png`. Rebuild: `python experiments/_common/run_dataset.py bdappv_ign` from the repo root.

## What was checked

| Check | Result |
|---|---|
| Source | Zenodo 7358126, `bdappv.zip` (8.2 GB, MD5 `45f99b49...` published). The archive is **not kept locally**, so the 80 local sample files cannot be tied to that checksum; per-file SHA-256 is recorded instead |
| Licence | Zenodo record: CC-BY-4.0. IGN subset: Licence Ouverte 2.0. Google subset: Google terms, **excluded** |
| Georeferencing | None. 400x400 RGBA PNG, no CRS, identity affine |
| Round-trip | **Not testable** (no CRS/affine); reason recorded. Not the reason for the verdict |
| Overlay | 3 real images with real masks. Outlines are on the correct roofs, but boundaries are loose. The edge check is **inconclusive** on two of three (best shift 6-7 px, about 1.2-1.4 m at 0.20 m GSD, with edge score no higher than the shifted average) |
| Labels | Binary mask PNG with anti-aliased values (threshold > 127). 77 components across 60 profiled images; median about 21.7 m2 using the published 0.20 m GSD |

## Blockers

1. No affine; cannot test georeferenced output.
2. Mask boundary precision: confirm by reviewing more overlays before training on it.
3. Keep the Google subset out of any training set.
4. Re-download the archive (or record how the sample was drawn) to close the checksum gap.

## Limits of this evidence

60 of 80 local files profiled; GSD is published, not measured.
