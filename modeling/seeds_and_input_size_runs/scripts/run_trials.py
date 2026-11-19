"""Seeds and input-size trials for the YOLO11s v1 candidate. Idempotent: finished steps are skipped.

    python scripts/run_trials.py --dry-run
    python scripts/run_trials.py                 # stage 1: seeds 1 and 2 at 320 px, seed 0 at 416 px
    python scripts/run_trials.py --stage2        # stage 2: seeds 1 and 2 at 416 px (run only if 416 looks better)
    python scripts/run_trials.py --stage3         # stage 3: 256 px and 640 px, seed 0
    python scripts/run_trials.py --summarize

Every run is YOLO11s from COCO weights on the Freetown dataset with the recipe of the earlier trials: 40 epochs, patience 10,
batch 16, flips 0.5/0.5, mosaic 1.0 (off for the last 10), scale 0.5, seed as named. Only the seed or the training/inference
size changes. Seed 0 at 320 px is the earlier run (`reports/reference/yolo11s_coco_seed0_320.json`).
Each run is scored with scripts/evaluate_yolo.py: confidence chosen on validation, test scored once, zoom z21 to z18.
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = "data/yolo_freetown"
STAGE1 = [("s1_320", 1, 320), ("s2_320", 2, 320), ("s0_416", 0, 416)]
STAGE2 = [("s1_416", 1, 416), ("s2_416", 2, 416)]
# stage 3: the two ends of the input-size range, seed 0. 640 px does not fit batch 16 in 6 GB, so it trains with batch 8 (the only other change).
STAGE3 = [("s0_256", 0, 256, 16), ("s0_640", 0, 640, 8)]


def report(name: str) -> Path:
    return ROOT / "reports" / f"eval_{name}.json"


def steps(plan, dry: bool) -> None:
    for tag, seed, imgsz, *rest in plan:
        batch = rest[0] if rest else 16
        name = f"yolo11s_{tag}"
        cmds = []
        if not (ROOT / "runs" / name / "weights" / "best.pt").exists():
            cmds.append([sys.executable, "scripts/train_yolo.py", "--regime", "base", "--data", f"{DATA}/dataset.yaml", "--weights", "yolo11s.pt",
                         "--name", name, "--imgsz", str(imgsz), "--set", "epochs=40", f"batch={batch}", "patience=10", f"seed={seed}", "workers=4"])
        if not report(name).exists():
            cmds.append([sys.executable, "scripts/evaluate_yolo.py", "--weights", f"runs/{name}/weights/best.pt", "--data-dir", DATA,
                         "--imgsz", str(imgsz), "--out", str(report(name))])
        for cmd in cmds:
            print(" ".join(cmd), flush=True)
            if not dry:
                subprocess.run(cmd, check=True, cwd=ROOT)


def load(name_or_path) -> dict | None:
    p = Path(name_or_path) if str(name_or_path).endswith(".json") else report(name_or_path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def summarize() -> None:
    ref0 = load(ROOT / "reports" / "reference" / "yolo11s_coco_seed0_320.json")
    groups = {
        256: [("seed 0", load("yolo11s_s0_256"))],
        320: [("seed 0 (earlier run)", ref0), ("seed 1", load("yolo11s_s1_320")), ("seed 2", load("yolo11s_s2_320"))],
        416: [("seed 0", load("yolo11s_s0_416")), ("seed 1", load("yolo11s_s1_416")), ("seed 2", load("yolo11s_s2_416"))],
        640: [("seed 0 (batch 8)", load("yolo11s_s0_640"))],
    }
    print("| Input | Run | AP50 | P | R | F1 | R <16 | R 16-32 | R >32 | FP/km2 | AP50 z19 | AP50 z18 | conf |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    stats = {}
    for size, runs in groups.items():
        vals = []
        for label, r in runs:
            if r is None:
                print(f"| {size} | {label} | (not run) |||||||||||")
                continue
            z = r["test"]["z21"]
            c, rs = z["at_conf"], z["recall_by_size"]
            row = dict(ap50=z["ap50"], f1=c["f1"], p=c["precision"], r=c["recall"], r16=rs["<16px"]["recall"], z19=r["test"]["z19"]["ap50"], z18=r["test"]["z18"]["ap50"])
            vals.append(row)
            print(f"| {size} | {label} | {z['ap50']:.3f} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.3f} | {rs['<16px']['recall']:.2f} | {rs['16-32px']['recall']:.2f} | "
                  f"{rs['>32px']['recall']:.2f} | {z['negatives']['fp_per_km2']:.0f} | {r['test']['z19']['ap50']:.3f} | {r['test']['z18']['ap50']:.3f} | {r['conf_chosen_on_val']} |")
        stats[size] = vals
    print("\n| Input | n runs | AP50 mean (min to max) | F1 mean (min to max) | z18 AP50 mean | R<16 mean |\n|---|---|---|---|---|---|")
    for size, vals in stats.items():
        if vals:
            f = lambda k: f"{statistics.mean(v[k] for v in vals):.3f} ({min(v[k] for v in vals):.3f} to {max(v[k] for v in vals):.3f})"
            print(f"| {size} | {len(vals)} | {f('ap50')} | {f('f1')} | {statistics.mean(v['z18'] for v in vals):.3f} | {statistics.mean(v['r16'] for v in vals):.2f} |")
    json.dump(stats, open(ROOT / "reports" / "seed_summary.json", "w"), indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--stage3", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    steps(STAGE3 if a.stage3 else STAGE2 if a.stage2 else STAGE1, a.dry_run)


if __name__ == "__main__":
    main()
