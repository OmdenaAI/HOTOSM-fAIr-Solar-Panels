"""Read CRS, affine and GSD from a raster itself (never from a landing page)."""
import json
import math
import sys

import rasterio

def report(path):
    with rasterio.open(path) as ds:
        t = ds.transform
        out = {
            "file": str(path),
            "size_px": [ds.width, ds.height],
            "bands": ds.count,
            "dtype": ds.dtypes[0],
            "crs": ds.crs.to_string() if ds.crs else None,
            "affine": list(t)[:6],
            "georeferenced": bool(ds.crs) and not t.is_identity,
        }
        if out["georeferenced"]:
            if ds.crs.is_geographic:
                lat = (ds.bounds.top + ds.bounds.bottom) / 2
                gx = abs(t.a) * 111_320 * math.cos(math.radians(lat))
                gy = abs(t.e) * 111_320
                out["gsd_m"] = [round(gx, 4), round(gy, 4)]
            else:
                out["gsd_m"] = [abs(t.a), abs(t.e)]
                out["crs_unit"] = ds.crs.linear_units
        else:
            out["gsd_m"] = None
        return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(report(p), indent=2))
