"""SolarDK (OSF aj539): read the first ~30 MB of part_00 (tar.gz) and inspect the
first few images. Usage: solardk_check.py OUTDIR"""
import sys, tarfile, zlib, io, requests
from pathlib import Path
import rasterio
from PIL import Image

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
r = requests.get("https://osf.io/download/nqukm/", headers={"Range": "bytes=0-31457279"}, timeout=120)
print("status", r.status_code, "bytes", len(r.content))
blob = r.content
tf = tarfile.open(fileobj=io.BytesIO(blob), mode="r|gz")
seen = 0
try:
    for m in tf:
        if not m.isfile():
            continue
        data = tf.extractfile(m).read()
        p = out / Path(m.name).name
        p.write_bytes(data)
        info = {"name": m.name, "bytes": len(data)}
        try:
            with rasterio.open(p) as ds:
                info.update(crs=str(ds.crs), affine=list(ds.transform)[:6], size=[ds.width, ds.height], count=ds.count)
        except Exception:
            im = Image.open(p); info.update(pil=im.size, mode=im.mode)
        print(info)
        seen += 1
        if seen >= 6: break
except (EOFError, tarfile.ReadError, zlib.error) as e:
    print("truncated stream:", e)
