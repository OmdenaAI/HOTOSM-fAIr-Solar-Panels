"""Read CRS/affine/GSD and label class counts from KIT RADAR label GeoTIFFs. Usage: kit_check.py DIR"""
import json, sys
from pathlib import Path
import numpy as np
import rasterio
from raster_report import report

for p in sorted(Path(sys.argv[1]).glob("*.tif")):
    r = report(p)
    with rasterio.open(p) as ds:
        a = ds.read(1)
        vals, cnt = np.unique(a, return_counts=True)
        r["class_pixels"] = {int(v): int(c) for v, c in zip(vals, cnt)}
        r["nodata"] = ds.nodata
    print(json.dumps(r))
