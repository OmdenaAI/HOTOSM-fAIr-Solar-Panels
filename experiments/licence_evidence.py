"""Collect machine-readable licence evidence per source (labels and imagery recorded separately).
Writes licence_evidence.json next to this script."""
import json
from pathlib import Path
import requests

def get(u, **kw):
    return requests.get(u, timeout=40, **kw).json()

ev = {}
z = get("https://zenodo.org/api/records/14607339")["metadata"]
ev["KakumaAerial"] = {"record": "zenodo 14607339 v1.0.0", "record_licence": z["license"]["id"],
                      "labels": "OSM-derived (ODbL) + manual; not stated in Zenodo metadata", "imagery": "OpenAerialMap scenes; per-scene licence not in record"}
h = get("https://huggingface.co/api/datasets/hotosm/fAIr-guru-td-solar")
ev["HOT Freetown"] = {"record": "hf hotosm/fAIr-guru-td-solar", "record_licence": [t for t in h["tags"] if t.startswith("license:")],
                      "labels": "OSM features -> ODbL", "imagery": "OAM project 50661 -> check OAM scene licence"}
o = get("https://api.osf.io/v2/nodes/aj539/")["data"]["attributes"]
ev["SolarDK"] = {"record": "osf aj539", "record_licence": o.get("node_license"), "labels": "NOT READABLE (OSF license field has holder only)",
                 "imagery": "GeoDanmark, terms not in record"}
f = get("https://api.figshare.com/v2/articles/22081091")
ev["Maxar Germany"] = {"record": "figshare 22081091 (labels)", "record_licence": f["license"]["name"], "labels": f["license"]["name"],
                       "imagery": "TIFs hosted by Maxar product-samples page; unreachable on 2026-10-25, licence unverified"}
Path(__file__).with_name("licence_evidence.json").write_text(json.dumps(ev, indent=2))
print(json.dumps(ev, indent=2))
