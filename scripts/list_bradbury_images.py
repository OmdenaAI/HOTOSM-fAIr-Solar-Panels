"""List image filenames referenced by the Bradbury polygon GeoJSON.

Use this to identify which USGS TIFF to download before running `prepare`.

Usage:
    python scripts/list_bradbury_images.py data/raw/bradbury/SolarArrayPolygons.geojson --top 20
"""
import argparse
import json
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser(description="List Bradbury image names with annotation counts")
p.add_argument("geojson", type=Path, help="Path to SolarArrayPolygons.geojson")
p.add_argument("--top", type=int, default=20, help="How many names to show (default: 20)")
a = p.parse_args()

obj = json.loads(a.geojson.read_text(encoding="utf-8"))
count = Counter()
for f in obj.get("features", []):
    n = (f.get("properties") or {}).get("image_name")
    if n:
        count[str(n)] += 1

if not count:
    raise SystemExit("No image_name field found; inspect the source schema before downloading imagery.")

print("Most frequently annotated original TIFF filenames:")
for name, c in count.most_common(a.top):
    print(f"{c:>5} polygons  {name}")
