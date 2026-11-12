"""Sample data preparation for HOT fAIr Solar Panels.

Supported datasets:
  - Bradbury / Duke (Figshare, ~30 cm, CC0 annotations)
  - Jiang PV01 (Zenodo, 10 cm, CC-BY-4.0)
  - Jiang PV03 (Zenodo split-ZIP, 30 cm, CC-BY-4.0)
  - Queens NYC (Zenodo, ~15 cm, CC-BY-4.0 labels)
  - BDAPPV IGN (HuggingFace, ~20 cm, IGN Etalab OL 2.0 / masks CC-BY-4.0)
  - KakumaAerial (OAM, conditional)

Each dataset loader yields (source_name, image_name, image_array, annotations, provenance).
Annotations are Shapely geometry objects in image pixel coordinates.

Usage:
  python -m solar_panels prepare --auto --output outputs/sample_run
  python -m solar_panels inspect --jiang-pv01 data/raw/PV01.zip
"""
