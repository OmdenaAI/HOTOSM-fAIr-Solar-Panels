# Conditional dataset check: catalog update (2026-10-25)

Scope: the five conditional sources plus the two unopened leads. "Opened" means a sample was read locally or its raster header was read remotely by a script in this folder. Licences are recorded separately for labels and imagery. This is an engineering assessment, not legal clearance.

## Decisions

| Dataset | Decision | Reason |
|---|---|---|
| KakumaAerial v1.0.0 | **Conditional** | Opened. Georeferenced (EPSG:32636, 4 bands). Measured GSD is 4.8-6.0 cm, so the "5-10 cm" claim is only partly right: no 10 cm. Zenodo record is CC BY 4.0; labels derive from OSM (ODbL) and the OAM scene licence is not in the record. Needs a scene-licence check. |
| HOT Freetown (`hotosm/fAIr-guru-td-solar`) | **Conditional** (leaning accept) | Opened header: EPSG:3857, GSD 0.0746 m, 3 bands uint8, matches the OAM reference. Hugging Face tags: CC-BY-4.0 and ODbL. Labels are OSM (ODbL share-alike). Imagery licence is per OAM project 50661 and not verified. |
| OpenStat Madagascar | **Conditional, blocked** | Not opened. Download needs registration. Account creation is not done by the agent. Format, CRS and GSD unknown. |
| SolarDK (OSF aj539) | **Reject for georeferenced training** | Opened. PNG 320x320, no CRS or affine, so it cannot test georeferenced output. OSF licence field holds only the holder (Otovo AS), no licence text. Reconsider only as a non-georeferenced classification set once the licence is confirmed. |
| Maxar Germany (Clark & Pacifici 2023) | **Conditional, blocked** | Labels: figshare 22081091, CC BY 4.0, YOLT text in normalised pixel coordinates, no affine. Image TIFs are hosted on a Maxar page that did not respond on 2026-10-25 (no HTTP response), so imagery, CRS, GSD (31 cm native, 15.5 cm HD per paper) and imagery licence are unverified. |
| Lead: 3D-PV-Locator (NRW) | **Conditional, blocked** | Not opened. README lists 100,000+ classification images, 4,000+ segmentation images and NRW 3D building GeoJSON on `s3://pv4ger/`. Anonymous access returns AccessDenied (requester pays), so Engineer 2 must supply AWS credentials. Repo says 10 cm GSD; code is MIT; no data licence stated, imagery from openNRW. CRS and image size not stated. |
| Lead: German ground-mounted PV labels (KIT RADAR, doi:10.35097/ggptxqgmqqczjp7v) | **Conditional** | Opened 3 automatic Hesse label tiles (`kit_check.py`): 5000x5000 px, EPSG:25832, affine 0.2 m, class 1 (rooftop) and 2 (ground-mounted) present, background stored as nodata=0. Dtype differs between tiles (int8 vs uint8). Manual NRW labels and imagery not yet checked. Labels only: 0.2 m, EPSG:25832, classes 0/1 rooftop/2 ground-mounted, CC BY-SA 4.0 (share-alike on derived labels). Imagery must come from Hesse/NRW portals. Ground-mounted farms are likely too large for a 256 px chip, as with PV03. |

## Measured raster facts

| Source | CRS | Affine pixel size | GSD (m) | Bands | Script |
|---|---|---|---|---|---|
| Kakuma chips (3 sources sampled, 8 chips) | EPSG:32636 | 0.0481, 0.0497, 0.0599 | 0.048-0.060 | 4 | `kakuma_check.py` |
| Freetown project 50661 | EPSG:3857 | 0.07465 | 0.0746 (Web Mercator, not ground metres at this latitude) | 3 | `freetown_check.py` |
| SolarDK sample | none | identity | unknown | 3 | `solardk_check.py` |
| KIT RADAR labels (3 Hesse tiles) | EPSG:25832 | 0.2 | 0.2 | 1 | kit_check.py |
| Jiang BMP | none verified | none | cannot test georeferenced output | n/a | not rerun |

Note on Freetown: EPSG:3857 pixel size overstates ground distance. At about 8.5 N the true ground size is roughly 0.074 x cos(8.5 deg), about 0.0738 m. The difference is under 1%.

## Licence evidence (labels vs imagery)

Raw output: `licence_evidence.json` (from `licence_evidence.py`).

| Source | Labels | Imagery |
|---|---|---|
| Kakuma | Zenodo CC BY 4.0; OSM-derived part is ODbL | OAM scenes, licence per scene, not in record |
| Freetown | OSM features, ODbL; HF tags CC-BY-4.0 + ODbL | OAM project 50661, not verified |
| SolarDK | not readable | GeoDanmark, terms not in record |
| Maxar Germany | CC BY 4.0 (figshare) | not verified (host unreachable) |
| OpenStat | CC BY 4.0 per earlier catalog entry, not rechecked | not checked |
| 3D-PV-Locator | not stated | openNRW, terms not retrieved |
| KIT ground-mounted | CC BY-SA 4.0 | not included |

## Blockers and owners

Names are roles from the existing readiness doc; confirm named owners on the ticket.

| Blocker | Owner |
|---|---|
| OpenStat registration and per-scene imagery rights | IC1 / PM |
| SolarDK licence text (ask authors or DTU/Otovo) | IC1 / PM |
| OAM per-scene licences for Kakuma and Freetown | Engineer 2, then Omar/HOT for any conflict |
| Maxar image chips: page unreachable, retry or ask Maxar; confirm imagery licence | Engineer 2 (retry), IC1 / PM (licence) |
| 3D-PV-Locator: AWS credentials for the requester-pays bucket (Engineer 2); data licence, README only says MIT for code and openNRW as image source | Engineer 2 (access), IC1 / PM (licence) |
| KIT labels: pick imagery source (Hesse/NRW portals), decide on CC BY-SA, sample a manual-label tile | Engineer 2, Omar (CC BY-SA call) |
| Jiang BMP files have no verified affine | Engineer 2 (use GeoTIFF sources for georeferenced tests) |

## Not done

- No commits made: the ticket ID was not given, and commits must link to it.
- The catalog is a local Markdown file, not yet a Google Doc in the project Drive folder. No link is on the ticket.
- No notebooks, scripts only. Raster samples are in the system temp folder, not the repo.
- OpenStat, Maxar imagery and 3D-PV-Locator were not opened; KIT was opened with automatic Hesse labels only.
