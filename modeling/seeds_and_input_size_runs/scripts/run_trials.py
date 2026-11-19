"""Seeds and input-size trials for the YOLO11s v1 candidate. Idempotent: finished steps are skipped.

    python scripts/run_trials.py --dry-run
    python scripts/run_trials.py                 # stage 1: seeds 1 and 2 at 320 px, seed 0 at 416 px
    python scripts/run_trials.py --stage2        # stage 2: seeds 1 and 2 at 416 px (run only if 416 looks better on validation)
    python scripts/run_trials.py --stage3         # stage 3: 256 px and 640 px, seed 0
    python scripts/run_trials.py --summarize

Every run is YOLO11s from COCO weights on the Freetown dataset with the recipe of the earlier trials: 40 epochs, patience 10,
batch 16, flips 0.5/0.5, mosaic 1.0 (off for the last 10), scale 0.5, seed as named. Only the seed or the training/inference
size changes. Seed 0 at 320 px is the earlier run (`reports/reference/yolo11s_coco_seed0_320.json`).
Each run is scored with scripts/evaluate_yolo.py: confidence chosen on validation, validation and test scored at zoom z21 to
z18. The input size is chosen on the validation block; the test block is reported once per run.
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
                         "--out", str(report(name))])
        for cmd in cmds:
            print(" ".join(cmd), flush=True)
            if not dry:
                subprocess.run(cmd, check=True, cwd=ROOT)


def load(name_or_path) -> dict | None:
    p = Path(name_or_path) if str(name_or_path).endswith(".json") else report(name_or_path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(x, nd=3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def row_of(r: dict) -> dict:
    """One flat row per report: validation (the selection numbers) and test (reported once)."""
    v0, t0 = r.get("val", {}).get("z21"), r["test"]["z21"]
    c = r["val_at_native"]
    return dict(
        imgsz=r.get("imgsz"), conf=r["conf_chosen_on_val"],
        val_ap50=v0["ap50"] if v0 else None, val_p=c["precision"], val_r=c["recall"], val_f1=c["f1"],
        val_r16=v0["recall_by_size"]["<16px"]["recall"] if v0 else None,
        val_z18=r["val"]["z18"]["ap50"] if "z18" in r.get("val", {}) else None,
        ap50=t0["ap50"], p=t0["at_conf"]["precision"], r=t0["at_conf"]["recall"], f1=t0["at_conf"]["f1"],
        r16=t0["recall_by_size"]["<16px"]["recall"], r16_32=t0["recall_by_size"]["16-32px"]["recall"], r32=t0["recall_by_size"][">32px"]["recall"],
        fp_km2=t0["negatives"]["fp_per_km2"], z19=r["test"]["z19"]["ap50"], z18=r["test"]["z18"]["ap50"],
    )


def mean_range(rows, key, nd=3) -> str:
    vals = [x[key] for x in rows if x[key] is not None]
    if not vals:
        return "n/a"
    return f"{statistics.mean(vals):.{nd}f}" + (f" ({min(vals):.{nd}f} to {max(vals):.{nd}f})" if len(vals) > 1 else "")


def summarize() -> None:
    ref0 = load(ROOT / "reports" / "reference" / "yolo11s_coco_seed0_320.json")
    groups = {
        256: [("seed 0", load("yolo11s_s0_256"))],
        320: [("seed 0 (earlier run)", ref0), ("seed 1", load("yolo11s_s1_320")), ("seed 2", load("yolo11s_s2_320"))],
        416: [("seed 0", load("yolo11s_s0_416")), ("seed 1", load("yolo11s_s1_416")), ("seed 2", load("yolo11s_s2_416"))],
        640: [("seed 0 (batch 8)", load("yolo11s_s0_640"))],
    }
    rows = {size: [(label, row_of(r)) for label, r in runs if r is not None] for size, runs in groups.items()}
    for size, runs in groups.items():
        for label, r in runs:
            if r is None:
                print(f"{size} px, {label}: not run")

    print("\nValidation, native zoom (the input size is chosen here)\n")
    print("| Input | Run | conf | val AP50 | val P | val R | val F1 | val R <16 px | val AP50 z18 |\n|---|---|---|---|---|---|---|---|---|")
    for size, runs in rows.items():
        for label, x in runs:
            print(f"| {size} | {label} | {x['conf']} | {fmt(x['val_ap50'])} | {fmt(x['val_p'], 2)} | {fmt(x['val_r'], 2)} | {fmt(x['val_f1'])} | "
                  f"{fmt(x['val_r16'], 2)} | {fmt(x['val_z18'])} |")
    print("\n| Input | n runs | val AP50 mean (min to max) | val F1 mean (min to max) | val R <16 px mean | val AP50 z18 mean |\n|---|---|---|---|---|---|")
    for size, runs in rows.items():
        if runs:
            xs = [x for _, x in runs]
            print(f"| {size} | {len(xs)} | {mean_range(xs, 'val_ap50')} | {mean_range(xs, 'val_f1')} | {mean_range(xs, 'val_r16', 2)} | {mean_range(xs, 'val_z18')} |")

    print("\nTest, scored once per run after the choice\n")
    print("| Input | Run | AP50 | P | R | F1 | R <16 | R 16-32 | R >32 | FP/km2 | AP50 z19 | AP50 z18 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for size, runs in rows.items():
        for label, x in runs:
            print(f"| {size} | {label} | {fmt(x['ap50'])} | {fmt(x['p'], 2)} | {fmt(x['r'], 2)} | {fmt(x['f1'])} | {fmt(x['r16'], 2)} | {fmt(x['r16_32'], 2)} | "
                  f"{fmt(x['r32'], 2)} | {fmt(x['fp_km2'], 0)} | {fmt(x['z19'])} | {fmt(x['z18'])} |")
    print("\n| Input | n runs | AP50 mean (min to max) | F1 mean (min to max) | z18 AP50 mean | R <16 mean |\n|---|---|---|---|---|---|")
    for size, runs in rows.items():
        if runs:
            xs = [x for _, x in runs]
            print(f"| {size} | {len(xs)} | {mean_range(xs, 'ap50')} | {mean_range(xs, 'f1')} | {mean_range(xs, 'z18')} | {mean_range(xs, 'r16', 2)} |")
    summary = {str(size): [dict(run=label, **x) for label, x in runs] for size, runs in rows.items()}
    (ROOT / "reports" / "seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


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
