"""COCO start against pretrained start with gradual unfreezing on a few tiles of a new area (Kakuma/Kalobeyei). Idempotent: finished steps are skipped.

    python scripts/run_kakuma_trials.py --dry-run
    python scripts/run_kakuma_trials.py                      # zero-shot, COCO start and gradual unfreezing on splits s0 to s2
    python scripts/run_kakuma_trials.py --splits 0 --arms gradual
    python scripts/run_kakuma_trials.py --summarize

Needs `data/kakuma_adapt/s0..s2` (see scripts/build_kakuma_adaptation_sets.py), `weights/pretrainA_best.pt` and `yolo11s.pt`.
Arms (same recipes as `run_trials.py`, 320 px, AdamW, cosine schedule, training seed = split number):
  coco_lr1e-3   COCO weights, all layers, 1e-3
  gradual       pretrain A weights; head only (1e-3, 8 epochs), neck and head (5e-4, 10), everything (2e-4, 12)
  zero_shot     pretrain A weights scored as they are, no training on the split (reference)
Scores: validation and test of each split at native size, confidence chosen on validation, test scored once (scripts/evaluate_kakuma.py).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_trials import ARMS, COMMON, PRETRAIN, check_inputs, mark_trained, trained  # noqa: E402

DATA = ROOT / "data" / "kakuma_adapt"
LABELS = {"zero_shot": "pretrain A, no training on the split", "coco_lr1e-3": "COCO start, all layers, lr 1e-3", "gradual": "pretrain A start, gradual unfreezing"}


def report(arm: str, split: int) -> Path:
    return ROOT / "reports" / f"eval_kakuma_{arm}_s{split}.json"


def steps(arms, splits, dry: bool) -> None:
    if not dry:
        absent = [f"s{s}" for s in splits if not (DATA / f"s{s}" / "manifest.json").is_file()]
        if absent:
            raise SystemExit(f"{DATA} lacks {absent}: run scripts/build_kakuma_adaptation_sets.py first (see the README)")
        check_inputs(PRETRAIN, "yolo11s.pt")
    for split in splits:
        data = f"data/kakuma_adapt/s{split}"
        for arm in arms:
            name = f"kakuma_{arm}_s{split}"
            if report(arm, split).exists():  # scored runs are finished
                continue
            cmds, weights = [], PRETRAIN
            if arm != "zero_shot":
                start, phases = ARMS[arm]
                weights = start
                for suffix, epochs, extra in phases:
                    pname = name + suffix
                    if not trained(pname):
                        sets = list(COMMON)
                        if epochs:
                            sets = [s for s in sets if not s.startswith(("epochs=", "patience="))] + [f"epochs={epochs}", "patience=100", "warmup_epochs=1"]
                        cmds.append([sys.executable, "scripts/train_yolo.py", "--regime", "base", "--data", f"{data}/dataset.yaml", "--weights", weights,
                                     "--name", pname, "--imgsz", "320", "--set", *sets, f"seed={split}", *extra])
                    weights = f"runs/{pname}/weights/best.pt"
            if not report(arm, split).exists():
                cmds.append([sys.executable, "scripts/evaluate_kakuma.py", "--weights", weights, "--data-dir", data, "--out", str(report(arm, split))])
            for cmd in cmds:
                print(" ".join(cmd), flush=True)
                if not dry:
                    if subprocess.run(cmd, cwd=ROOT).returncode:
                        raise SystemExit(f"step failed: {' '.join(cmd[1:])} (see the message above)")
                    if cmd[1] == "scripts/train_yolo.py":
                        mark_trained(cmd[cmd.index("--name") + 1])


def scores(r: dict) -> dict:
    t, v = r["test"], r["val"]
    return dict(val_ap50=v["ap50"], val_f1=v["at_conf"]["f1"], ap50=t["ap50"], p=t["at_conf"]["precision"], r=t["at_conf"]["recall"], f1=t["at_conf"]["f1"],
                r16_32=(t["recall_by_size"]["16-32px"]["recall"] or 0.0), r32=(t["recall_by_size"][">32px"]["recall"] or 0.0), conf=r["conf_chosen_on_val"])


def summarize() -> None:
    table = {arm: {s: scores(json.loads(report(arm, s).read_text(encoding="utf-8"))) for s in range(3) if report(arm, s).exists()} for arm in LABELS}
    if not any(table.values()):
        raise SystemExit("no Kakuma reports in reports/: run the trials first")
    print("| Start | Split | val AP50 | val F1 | AP50 | P | R | F1 |\n|---|---|---|---|---|---|---|---|")
    for arm, per in table.items():
        for s, x in per.items():
            print(f"| {LABELS[arm]} | s{s} | {x['val_ap50']:.3f} | {x['val_f1']:.3f} | {x['ap50']:.3f} | {x['p']:.2f} | {x['r']:.2f} | {x['f1']:.3f} |")
        if len(per) > 1:
            m = {k: statistics.mean(v[k] for v in per.values()) for k in ("val_ap50", "val_f1", "ap50", "f1")}
            lo_hi = {k: (min(v[k] for v in per.values()), max(v[k] for v in per.values())) for k in ("val_ap50", "val_f1", "ap50", "f1")}
            print(f"| *{LABELS[arm]}, mean of {len(per)}* | | {m['val_ap50']:.3f} ({lo_hi['val_ap50'][0]:.3f} to {lo_hi['val_ap50'][1]:.3f}) | {m['val_f1']:.3f} ({lo_hi['val_f1'][0]:.3f} to {lo_hi['val_f1'][1]:.3f}) "
                  f"| {m['ap50']:.3f} ({lo_hi['ap50'][0]:.3f} to {lo_hi['ap50'][1]:.3f}) | | | {m['f1']:.3f} ({lo_hi['f1'][0]:.3f} to {lo_hi['f1'][1]:.3f}) |")
    a, b = table["gradual"], table["coco_lr1e-3"]
    both = sorted(set(a) & set(b))
    if both:
        print("\nPaired difference, gradual unfreezing minus COCO start (same tiles):\n")
        print("| Split | val AP50 | val F1 | test AP50 | test F1 |\n|---|---|---|---|---|")
        diffs = {k: [] for k in ("val_ap50", "val_f1", "ap50", "f1")}
        for s in both:
            for k in diffs:
                diffs[k].append(a[s][k] - b[s][k])
            print(f"| s{s} | " + " | ".join(f"{a[s][k] - b[s][k]:+.3f}" for k in diffs) + " |")
        print("| mean | " + " | ".join(f"{statistics.mean(v):+.3f}" for v in diffs.values()) + " |")
    (ROOT / "reports" / "kakuma_summary.json").write_text(json.dumps({arm: {str(s): x for s, x in per.items()} for arm, per in table.items()}, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", choices=list(LABELS), default=list(LABELS))
    ap.add_argument("--splits", nargs="*", type=int, choices=[0, 1, 2], default=[0, 1, 2])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize() if a.summarize else steps(a.arms, a.splits, a.dry_run)


if __name__ == "__main__":
    main()
