"""Open one KakumaAerial (Zenodo 14607339 v1.0.0) chip via HTTP range requests
and read CRS / affine / GSD from the raster. Usage: kakuma_check.py OUTDIR"""
import json
import sys
from pathlib import Path

from remotezip import RemoteZip

from raster_report import report

URL = "https://zenodo.org/records/14607339/files/chipped_segmentation-background-building-solar.zip"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
with RemoteZip(URL) as z:
    infos = [i for i in z.infolist() if i.filename.lower().endswith((".tif", ".tiff")) and not i.filename.startswith("__MACOSX")]
    print(len(infos), "tifs; example names:", [i.filename for i in infos[:3]])
    print("all entries sample:", [i.filename for i in z.infolist()[:6]])
    pick = min(infos, key=lambda i: i.file_size) if infos else None
    if pick:
        print("extracting", pick.filename, pick.file_size)
        z.extract(pick, out)
        print(json.dumps(report(out / pick.filename), indent=2))

# GSD spread over 8 evenly spaced image chips (not just one)
with RemoteZip(URL) as z:
    imgs = sorted((i for i in infos if "/images/" in i.filename), key=lambda i: i.filename)
    step = max(1, len(imgs) // 8)
    for i in imgs[::step][:8]:
        z.extract(i, out)
        r = report(out / i.filename)
        print(Path(i.filename).name, r["crs"], r["bands"], r["gsd_m"][0])
