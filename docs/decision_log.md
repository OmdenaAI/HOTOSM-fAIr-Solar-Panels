# Solar Panels: decision log

Owner: Solar Panels engineer. Updated 2026-10-29.

Every question has either a recorded HOT answer or a labelled safe assumption. Sources for answers are the Freetown reference labels, HOT's feedback, the 7 Oct 2026 HOT biweekly meeting as recorded in `Sprint1/dataset-readiness.md`, and the HOT contributing specification as summarised in the swimming-pool walkthrough. Assumptions stay in force until HOT replies; a reply replaces the assumption and is added to the reply log at the bottom.

| # | Question | Answer or assumption | 
|---|---|---|
| Q1 | Output geometry: boxes or polygons? | Follow the Freetown reference labels (`hotosm/fAIr-guru-td-solar`): one class `solar_panel`, one box per panel group derived from the polygon outline, as in the reference. Output is box-derived polygons in EPSG:4326. Exact segmentation footprints are a later comparison arm |
| Q2 | Rooftop or solar farms? | HOT accepted solar farms as a concept but paused them because of the panel-size median of the datasets. Work is rooftop only for now; farm-scale sets (Jiang PV03, median object about 8,000 m2) are deferred, not dropped |
| Q3 | Package licence: is AGPL-3.0-only acceptable? | Yes. `AGPL-3.0-only` is on HOT's list of allowed model licences (AGPL-3.0-only, MIT, Apache-2.0, BSD-3-Clause), so an Ultralytics-based package is accepted. Code, weights and each dataset keep separate rights notices |
| Q4 | May the Freetown OSM-derived labels be used for training? | Yes for this non-commercial humanitarian project, with OSM/ODbL attribution. Do not redistribute derived label files outside HOT, and do not reuse for commercial deployment without re-checking |

## First model

**YOLO11s detection**, one `solar_panel` class, box-derived polygon output in EPSG:4326.

Reasons: Q1 matches the Freetown reference format (boxes around panel groups), and Q3 removes the AGPL objection. It is the deployment baseline already named in the contract mapping.

Comparison arm after the first PR: DeepLabV3+ (segmentation) for footprint-level polygons. If HOT later asks for exact footprints (Q1), the first model changes to DeepLabV3+.

Still to check before the PR: the licence of the pretrained YOLO11s checkpoint and of every dataset used, as a separate chain from the package licence.

## Effects on the dataset evidence folders

- Q1: panel-level masks (Kakuma) need a merge rule to match group-level boxes.
- Q2: PV03 stays out while farms are paused.
- Q4: recorded in the Freetown and Kakuma licence fields (OSM-derived labels).
- Kakuma stays conditional until the OpenAerialMap per-scene licences are known.