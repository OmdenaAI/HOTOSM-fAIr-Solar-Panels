# Solar Panels: final dataset catalog


## 1. How "OAM matching" is defined

The reference is HOT's OAM Freetown set (`hotosm/fAIr-guru-td-solar`, OAM zoom 21, one-class boxes). Datasets are compared on:

- **GSD in the OAM band.** The band is 0.048-0.299 m/px (zoom 21 at latitude 50 to zoom 19 at the equator), from `Dataset_similarity_comparison.ipynb`.
- **Object size** (median box area in m², share under 10 m²).
- **Image look** (brightness, sharpness) and a Wasserstein distance (`w1_vs_ref`) to the reference.
- **Georeferencing**: can the dataset test fAIr's georeferenced GeoTIFF output at all?

The thresholds (10 m² "small", 0.35 size distance, 15-point share tolerance) are starting guesses from the similarity notebook and are not agreed.

## 2. Summary decision table

I was not told which five datasets were already accepted. Status below is my recommendation from the evidence, and "unchanged" means I did not re-open it in this ticket.

| Dataset | Status | One-line reason |
|---|---|---|
| OAM Freetown (HOT) | **Reference, conditional on imagery licence** | Georeferenced, 0.0746 m, EPSG:3857; OSM labels are ODbL |
| KakumaAerial | **Accepted** | Closest in look and provenance; measured 4.8-6.0 cm; labels are panel-level, not array-level |
| Jiang PV01 | **Accept** | 0.10 m, closest on object size; licence needs exact identifier check |
| Bradbury | **Accept with caveat** | CC0 labels; 0.30 m is just outside the OAM band; larger objects |
| Queens NYC | **Partial, review** | 0.152 m; sizes partly similar |
| PV4GER | **Different** | Larger objects; not a noise source but different size mix |
| BDAPPV IGN | **Conditional** | IGN Open Licence 2.0 only; Google subset excluded |
| Jiang PV03 | **Exclude** | Ground-mounted farms far larger than a 256 px chip; 0.30 m |
| Jiang PV08 | **Exclude** | 0.8 m/px, too coarse |
| DeepSolar (Roboflow v7) | **Hold, opened locally** | 256 px JPEGs with no CRS or affine, GSD unknown, augmentation baked into train, imagery provenance |
| OpenStat Madagascar | **Conditional, blocked** | Site Issue |
| SolarDK | **Reject for georeferenced training** | PNG 320x320, no CRS/affine |
| Maxar Germany | **Conditional, blocked** | Labels CC BY 4.0 in pixel coords; imagery host unreachable |
| 3D-PV-Locator (lead) | **Conditional, blocked** | Requester-pays S3; not opened |
| KIT German PV labels (lead) | **Conditional** | Opened 3 Hesse label tiles; labels only, CC BY-SA 4.0, needs imagery |

## 3. Detailed comparison (measured, from `comparison_table.csv`)

| Dataset | Label unit | GSD (m) | GSD source | Median object (m²) | Under 10 m² | In OAM GSD band | Look distance to OAM (W1) | Verdict |
|---|---|---|---|---|---|---|---|---|
| OAM Freetown | box from polygon | 0.0738 | published | 12.7 | 41% | yes | 0 | reference |
| KakumaAerial | mask component | 0.0497 (one chip); this ticket: 0.048-0.060 across 8 chips | measured | 0.89 | 97% | yes | 1.13 | different |
| Jiang PV01 | mask component | 0.10 | published | 20.1 | 29% | yes | 0.20 | similar |
| Queens NYC | panel polygon | 0.152 | measured | 23.8 | 15% | yes | 0.29 | partial, review |
| BDAPPV IGN | mask component | 0.20 | published | 34.4 | 4% | yes | 0.41 | different |
| PV4GER | mask component | 0.10 | published | 54.6 | 6% | yes | 0.60 | different |
| Bradbury | array footprint | 0.30 | measured | 49.7 | 9% | **no** (just above 0.299) | 0.69 | different |
| Jiang PV03 | mask component | 0.30 | published | 8,366 | 0% | **no** | 2.87 | exclude (needs more data) |

Notes on the sample sizes: Freetown, Kakuma and BDAPPV are capped samples; PV01 has 45 images and PV03 12. Treat these as first-pass numbers.

Reading the table:

1. **PV01 is the closest match** on size and look. Queens is partly similar. Both are rooftop sets.
2. **Kakuma matches OAM in scene type and provenance** (OAM imagery, small rooftop panels in Africa) but not in labelling. It labels each panel separately (median 0.9 m², 97% under 10 m²), while Freetown draws one box per panel group. The earlier findings flagged this as the main open decision.
3. **Bradbury, PV4GER and BDAPPV have larger objects** than OAM. They are not noise sources; their size mix differs.
4. **PV03 is out** on object size (ground farms) and GSD.
5. **Label granularity differs across every dataset** (array, panel, mask component, box). A common rule is needed before any combining.

## 4. Raster facts read in this ticket

All values come from the raster itself, read by the scripts listed.

| Source | CRS | Affine pixel size (m) | Bands / dtype | Georeferenced | Script |
|---|---|---|---|---|---|
| Kakuma chips (8 chips, 3 source scenes) | EPSG:32636 | 0.0481 (kakuma_15), 0.0497 (kakuma_17), 0.0599 (kalobeyei_03) | 4 (RGB + NoData), uint8 masks 1 band | yes | `kakuma_check.py` |
| Freetown project 50661 | EPSG:3857 | 0.07465 (ground size about 1% smaller at 8.5 N) | 3, uint8; 257,792 x 152,832 px | yes | `freetown_check.py` |
| SolarDK sample (6 PNGs) | none | identity | 3, 320x320 | **no** | `solardk_check.py` |
| KIT RADAR labels (3 Hesse tiles) | EPSG:25832 | 0.2 | 1; int8 on two tiles, uint8 on one; background = nodata 0 | yes | `kit_check.py` |
| Jiang BMP | none verified | none | n/a | **no** | not rerun; per ticket cannot test georeferenced output |

The ticket's Kakuma "5-10 cm" claim had no source. Measured values give 4.8-6.0 cm, so 10 cm does not appear in these chips. The earlier landing-page figure stays unsourced.

## 5. Licence evidence, labels and imagery separately

Raw output: `experiments/licence_evidence.json`.

| Source | Labels | Imagery | Open question |
|---|---|---|---|
| Freetown | OSM features, ODbL (share-alike); HF tags CC-BY-4.0 + ODbL | OAM project 50661, not verified | Which licence governs the imagery tiles? |
| Kakuma | Zenodo record CC BY 4.0; OSM-derived part ODbL | OAM scenes, per-scene licence not in record | Per-scene OAM licences and ODbL obligations |
| Bradbury | CC0 (Figshare dataset) | USGS imagery, separate deposits | Verify each city's image deposit |
| Jiang PV01/PV03 | Zenodo 5171712, plan says CC BY | UAV/aerial rights not stated | Exact licence identifier via Zenodo API |
| BDAPPV | Zenodo 7358126 | IGN: Open Licence 2.0; Google: Google terms | Exclude Google subset |
| SolarDK | **unconfirmed**. OSF field holds only "Otovo AS". The paper text (arXiv 2212.01260) has no dataset licence statement; arXiv's CC BY 4.0 covers the paper. A pasted claim of CC BY 4.0 cited a Nature article (s41597-023-01951-4) that is the BDAPPV dataset, not SolarDK, so it is not evidence. Code repo `radziko/dtu-project-DeepSolarDK` is MIT. | GeoDanmark, terms not in record | Ask authors / DTU / Otovo for a written licence |
| Maxar Germany | CC BY 4.0 (Figshare 22081091) | Maxar host unreachable on 2026-10-25 | Imagery licence unknown |
| OpenStat | CC BY 4.0 per earlier entry, not rechecked | not checked | Registration and per-scene rights |
| 3D-PV-Locator | authors' labels; no data licence stated (code is MIT) | openNRW, terms not retrieved | Data licence |
| KIT labels | CC BY-SA 4.0 (share-alike on derived labels) | not included | Whether CC BY-SA is acceptable |
| DeepSolar (Roboflow) | listing says CC BY 4.0 | underlying imagery possibly Google | Provenance |

HOT's 7 Oct meeting accepts CC BY-NC for the humanitarian project. That is a policy signal, not clearance of third-party image rights, ODbL share-alike, redistribution or commercial deployment.

## 6. Dataset notes

**OAM Freetown (reference).** 196,636 tiles, 2,818 with panels, 4,960 solar labels (OSM `generator:source=solar`, mostly array outlines, some points). Train/validation/test splits are by region. The `mask` column is empty: labels are shipped as GeoJSON. Version 0.1.1.

**KakumaAerial v1.0.0 (Zenodo 14607339).** Pre-chipped 256 px segmentation (269 MB) and full 17.3 GB tiles; solar masks, class 3 (or 4 with the boundary class). Chips are georeferenced. Pin v1.0.0 and its checksums (v1.0.1 also exists). The fourth band is a NoData flag and must be dropped for 3-channel models.

**SolarDK.** The OSF listing is a multipart tar.gz (parts 00-18, about 1 GB each). The first part streams fine. Folders: `bbr/positive`, `gentofte_trainval`, `herlev_test`. It supports classification and masks but not georeferenced output.

**Maxar Germany.** 2,542 PV objects in southern Germany; 31 cm native and 15.5 cm HD pairs per the paper. Labels are YOLT text (category, x-center, y-center, width, height), normalised to the chip, with no affine. Chips are TIFs hosted by Maxar.

**3D-PV-Locator.** 100,000+ classification images, 4,000+ segmentation images and NRW building GeoJSON on `s3://pv4ger/` (requester pays). Authors state 10 cm GSD. CRS and image size are not stated.

**KIT labels.** 0.2 m, EPSG:25832; classes 0 background, 1 rooftop, 2 ground-mounted. Automatic labels cover Hesse only; manual labels cover selected Hesse and NRW areas. Imagery comes from the Hesse and openNRW portals.

## 7. Blockers and owners

Roles come from the existing readiness doc. Replace with names before posting.

| # | Blocker|
|---|---|
| 1 | OpenStat website checking if issue has been addressed |
| 2 | SolarDK licence text |
| 3 | OAM per-scene licences (Kakuma, Freetown); ODbL obligations | 
| 4 | Maxar imagery host unreachable; imagery licence | 
| 5 | 3D-PV-Locator: AWS credentials and data licence | 
| 6 | KIT: imagery source, CC BY-SA decision, one manual-label tile |
| 7 | Kakuma labelling: panel-level vs array-level merge | 
| 8 | Jiang BMP lacks verified affine; use GeoTIFF sources for georeferenced tests | 
| 9 | DeepSolar: imagery origin and rights (export is Roboflow `deepsolar/deepsolar` v7); GSD cannot be read from the files | 

### DeepSolar

- 3,316 images: train 3,055, valid 131, test 130. COCO segmentation, one class `Solar-PV` (7,465 / 234 / 278 annotations).
- All sampled images are 256x256 JPEG (one 414x430 in valid). No CRS, no affine, so they cannot test georeferenced output.
- GSD is not in the files. The earlier 0.15 m figure came from an assumption about Google zoom 21 and stays unverified.
- Train is augmented: the README says 3 versions per source image with flips and 90-degree rotations. The 3,316 files come from 1,298 distinct source images, so train holds about 1,018 originals tripled. Split by source, not by file, to avoid leakage. I found no source image shared across splits.
- File names embed latitude/longitude (for example `33-4077...-111-866...` is Arizona, `30-26...-97-70...` is Texas). Some names start with `Screen`, which suggests screenshots.
- Licence: README says CC BY 4.0, provided by a Roboflow user. That does not clear the underlying basemap imagery.

## 8. What is not done

- OpenStat, Maxar imagery and 3D-PV-Locator were not opened.
- Accepted-dataset rows (PV01, Bradbury, Queens, PV4GER, BDAPPV, PV03, PV08) come from the similarity run