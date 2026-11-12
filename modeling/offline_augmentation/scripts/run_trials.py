"""Offline augmentation trials: YOLO11s on the Freetown train split plus offline augmented tiles. Idempotent: finished steps are skipped.

    python scripts/run_trials.py --dry-run
    python scripts/run_trials.py                # B2 (shrink mosaics) seeds 0 to 2, then B1 (rot90) seeds 0 to 2
    python scripts/run_trials.py --summarize

Every run is the recipe of the raw-data baseline (the seeds and input-size trial) (YOLO11s from COCO weights, 320 px, batch 16, patience 10, flips 0.5/0.5, mosaic 1.0 off for the last
10 epochs, scale 0.5, seed as named) with two changes: the dataset yaml lists the extra tiles of the arm, and the epoch count is cut so the
trainer sees the same number of images as the baseline: 40 epochs x 8,657 tiles = 346,280 images; B1 has 10,869 tiles and B2 10,757, so 32 epochs
(344,608 and 347,808 images). Val and test are the raw Freetown tiles of the baseline. Scoring is the baseline's `evaluate_yolo.py`.
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EPOCHS = {"B1": 32, "B2": 32}
PLAN = [("B2", 0), ("B2", 1), ("B2", 2), ("B1", 0), ("B1", 1), ("B1", 2)]
IMGSZ = 320


def run_name(arm: str, seed: int) -> str:
    return f"yolo11s_{arm}_s{seed}_{IMGSZ}"


def report(name: str) -> Path:
    return ROOT / "reports" / f"eval_{name}.json"


def run(plan, dry: bool) -> None:
    for arm, seed in plan:
        name = run_name(arm, seed)
        cmds = []
        if not (ROOT / "runs" / name / "weights" / "best.pt").exists():
            cmds.append([sys.executable, "scripts/train_yolo.py", "--regime", "base", "--data", f"data/dataset_{arm}.yaml", "--weights", "yolo11s.pt",
                         "--name", name, "--imgsz", str(IMGSZ), "--set", f"epochs={EPOCHS[arm]}", "batch=16", "patience=10", f"seed={seed}", "workers=4"])
        if not report(name).exists():
            cmds.append([sys.executable, "scripts/evaluate_yolo.py", "--weights", f"runs/{name}/weights/best.pt", "--data-dir", "data/yolo_freetown",
                         "--imgsz", str(IMGSZ), "--out", str(report(name))])
        for cmd in cmds:
            print(" ".join(cmd), flush=True)
            if not dry:
                subprocess.run(cmd, check=True, cwd=ROOT)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def row(r: dict) -> dict:
    t = r["test"]["z21"]
    return dict(
        ap50=t["ap50"], f1=t["at_conf"]["f1"], p=t["at_conf"]["precision"], r=t["at_conf"]["recall"],
        r16=t["recall_by_size"]["<16px"]["recall"], fp_km2=t["negatives"]["fp_per_km2"],
        z20=r["test"]["z20"]["ap50"], z19=r["test"]["z19"]["ap50"], z18=r["test"]["z18"]["ap50"],
    )


def summarize() -> None:
    base = ROOT / "reports" / "baseline_A0"
    groups = {
        "A0 baseline (raw, 40 epochs)": [load(base / "yolo11s_coco_seed0_320.json"), load(base / "eval_yolo11s_s1_320.json"), load(base / "eval_yolo11s_s2_320.json")],
        "B1 raw + rot90 (32 epochs)": [load(report(run_name("B1", s))) for s in range(3)],
        "B2 raw + shrink mosaics (32 epochs)": [load(report(run_name("B2", s))) for s in range(3)],
    }
    keys = ["ap50", "f1", "p", "r", "r16", "fp_km2", "z20", "z19", "z18"]
    lines = ["| Arm | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    out = {}
    for label, reports in groups.items():
        rows = [row(r) for r in reports if r]
        if not rows:
            continue
        out[label] = rows
        cells = []
        for k in keys:
            vals = [x[k] for x in rows]
            cells.append(f"{statistics.mean(vals):.3f} ({min(vals):.3f} to {max(vals):.3f})" if len(vals) > 1 else f"{vals[0]:.3f}")
        lines.append(f"| {label} | {len(rows)} | " + " | ".join(cells) + " |")
    (ROOT / "reports" / "summary.json").write_text(json.dumps(out, indent=2))
    (ROOT / "reports" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    else:
        run(PLAN, a.dry_run)


if __name__ == "__main__":
    main()
