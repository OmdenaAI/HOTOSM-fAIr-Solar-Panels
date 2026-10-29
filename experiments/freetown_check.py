"""Read CRS/affine/GSD of HOT Freetown imagery.tif header via /vsicurl (no 6 GB download)."""
import json
from raster_report import report
URL = "https://huggingface.co/datasets/hotosm/fAIr-guru-td-solar/resolve/main/stac/project-50661/imagery.tif"
print(json.dumps(report(URL), indent=2))
