"""Export an RF-DETR checkpoint to ONNX (opset 17, static batch 1, the checkpoint's own resolution) with rfdetr's exporter.

    python scripts/export_onnx.py --weights runs/zoomft_hardneg/checkpoint_best_total.pth --model small --out reports/onnx/rfdetr_s_hardneg
    python scripts/export_onnx.py --weights runs/rfdetr_n_384_online40_fix/checkpoint_best_total.pth --model nano --out reports/onnx/rfdetr_n_384_online40_fix
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--model", choices=["small", "nano"], default="small")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    if not a.weights.exists():
        ap.error(f"weights not found: {a.weights}")
    from evaluate_rfdetr import load_model

    model = load_model(a.weights, "cpu", a.model)
    res = model.model_config.resolution
    a.out.mkdir(parents=True, exist_ok=True)
    path = model.export(output_dir=str(a.out), format="onnx", opset_version=a.opset, batch_size=1, verbose=True)
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    info = dict(weights=str(a.weights), model=a.model, resolution=res, opset=a.opset, batch_size=1, onnx=str(path),
                size_mb=round(path.stat().st_size / 1e6, 1), sha256=digest)
    (a.out / "export_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
