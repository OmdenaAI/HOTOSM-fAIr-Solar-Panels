# Acceptance note: KakumaAerial v1.0.0

**Verdict: CONDITIONAL** (technical checks pass; imagery licence not cleared). The catalog row says "Accepted"; under the ticket's verdict rule (licence OK, alignment OK, round-trip passes) the licence item keeps it at conditional until blocker 1 is closed.

Ticket: <TICKET-KEY>. Evidence: `source.yml`, `sample_metadata.json`, `roundtrip.json`, `overlay.png`. Rebuild: `python experiments/_common/run_dataset.py kakuma_aerial` from the repo root.

## What was checked

| Check | Result |
|---|---|
| Source and integrity | Zenodo 14607339 v1.0.0. Local zip `chipped_building_solar.zip` is `chipped_segmentation-background-building-solar.zip` on Zenodo; MD5 matches the published value (`d7536a1e...`) |
| Georeferencing | 60 of 60 profiled chips (of 1,760) carry EPSG:32636 and a real affine; GSD 0.0481-0.0615 m from the affine |
| Round-trip (pixel -> CRS -> WGS84 -> CRS -> pixel, 200 label pixels) | max error < 1e-6 px; passes the 1 px threshold |
| Overlay | 3 real chips with real labels; outlines sit on the panel edges. Best edge shift 0-1 px in all three (edge score at zero shift is about 1.8x the shifted average) |
| Labels | Panel-level masks, class 3 = solar. Median component about 0.72 m2 (profiled chips) |
| Chip format | 256x256, 4 bands (RGB + NoData flag), uint8. Band 4 must be dropped for 3-channel models |

## Blockers

1. **Imagery licence.** Zenodo record is CC-BY-4.0, but the imagery is OpenAerialMap scenes with per-scene licences that the record does not state. Labels are partly OSM-derived (ODbL, share-alike). Owner: decision in the HOT questions ticket (Freetown/OSM label rights).
2. **Label granularity.** Panel-level masks vs Freetown's boxes around panel groups. Needs a merge rule before combining (see catalog section 3).
3. `overlay.png` contains crops of OAM imagery. Committed because the crops are small (0.6 MB) and the source is a published CC-BY record; remove it if blocker 1 resolves to "not redistributable".

## Limits of this evidence

Statistics come from 60 evenly spaced chips, not all 1,760. The alignment check measures edges only; it does not replace looking at the overlay.
