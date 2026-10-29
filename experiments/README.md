# experiments/: dataset evidence folders

One folder per candidate dataset. Each holds `source.yml` (URL, licence, SHA-256, download date), `sample_metadata.json`, `overlay.png`, `roundtrip.json` and `ACCEPTANCE_NOTE.md`. Every commit that touches these folders carries the ticket key.

| Folder | Verdict | Round-trip |
|---|---|---|
| `kakuma_aerial/` | conditional (imagery licence) | passes, < 1e-6 px |
| `jiang_pv01/` | conditional | impossible: no affine |
| `bdappv_ign/` | conditional | impossible: no affine |

Rebuild any folder from the repo root with `.venv/Scripts/python.exe -I experiments/_common/run_dataset.py <folder>`. Verdict rule: accepted = licence OK, alignment OK, round-trip passes; conditional = a fixable blocker is listed (a missing affine caps the verdict here); rejected = a blocker cannot be fixed.

Not yet in this layout: Bradbury (imagery TIFFs not downloaded locally), Freetown (header read remotely only), DeepSolar, SolarDK, KIT labels, Maxar, OpenStat, 3D-PV-Locator. Their earlier checks are still in this folder as flat scripts and in `FINAL_DATASET_CATALOG.md`.
