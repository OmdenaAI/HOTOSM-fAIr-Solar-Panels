"""Run the initialisation ablation: every arm in configs/init_ablation.yaml, every seed.

    python scripts/run_init_ablation.py --dry-run          # print the commands only
    python scripts/run_init_ablation.py --smoke            # 1 epoch on 5% of the data per arm: timing and plumbing
    python scripts/run_init_ablation.py                    # the real runs (skips any run whose eval report exists)
    python scripts/run_init_ablation.py --summarize        # table over seeds from reports/eval_abl_*.json

Each run is `train_yolo.py --regime base` followed by `evaluate_yolo.py`, so the threshold is chosen on the
validation split and the test split is scored once (EVALUATION_PROTOCOL.md). Run it with the python that has
torch and ultralytics.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def run_name(arm: str, seed: int, smoke: bool) -> str:
    return f"abl{'_smoke' if smoke else ''}_{arm}_s{seed}"


def commands(cfg: dict, arm: str, seed: int, smoke: bool) -> tuple[list[str], list[str], Path]:
    spec = cfg["arms"][arm]
    name = run_name(arm, seed, smoke)
    over = dict(cfg["train"], seed=seed, batch=spec["batch"])
    if smoke:
        over.update(epochs=1, fraction=0.05, patience=1)
    weights = ROOT / spec["weights"]
    train = [sys.executable, str(ROOT / "scripts" / "train_yolo.py"), "--regime", "base", "--data", str(ROOT / cfg["data"]),
             "--weights", str(weights.resolve()) if weights.exists() else spec["weights"],
             "--imgsz", str(cfg["imgsz"]), "--name", name, "--set", *[f"{k}={v}" for k, v in over.items()]]
    out = ROOT / "reports" / f"eval_{name}.json"
    evaluate = [sys.executable, str(ROOT / "scripts" / "evaluate_yolo.py"), "--weights", str(ROOT / "runs" / name / "weights" / "best.pt"),
                "--data-dir", str(ROOT / cfg["data_dir"]), "--imgsz", str(cfg["imgsz"]), "--out", str(out)]
    return train, evaluate, out


def summarize(cfg: dict) -> None:
    print(f"{'arm':<15}{'seeds':>6} {'AP50 z21':>16} {'F1 z21':>14} {'AP50 z19':>16} {'AP50 z18':>16} {'recall <16px':>14}")
    for arm in cfg["arms"]:
        reps = [json.loads(p.read_text(encoding="utf-8")) for s in cfg["seeds"]
                if (p := ROOT / "reports" / f"eval_{run_name(arm, s, False)}.json").exists()]
        if not reps:
            print(f"{arm:<15}{0:>6}  (no finished runs)")
            continue

        def ms(get):
            v = [get(r) for r in reps]
            return f"{statistics.mean(v):.3f} ±{(max(v) - min(v)) / 2:.3f}"

        small = lambda r: r["test"]["z21"]["recall_by_size"]["<16px"]["recall"] or 0.0
        print(f"{arm:<15}{len(reps):>6} {ms(lambda r: r['test']['z21']['ap50']):>16} {ms(lambda r: r['test']['z21']['at_conf']['f1']):>14} "
              f"{ms(lambda r: r['test']['z19']['ap50']):>16} {ms(lambda r: r['test']['z18']['ap50']):>16} {ms(small):>14}")
    print("\n± is half the range over seeds. A gap smaller than that is a tie (protocol rule 6).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "init_ablation.yaml")
    ap.add_argument("--arms", nargs="*", help="subset of arms")
    ap.add_argument("--seeds", nargs="*", type=int, help="subset of seeds")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 5%% of the data per arm")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    if a.summarize:
        return summarize(cfg)

    for arm in a.arms or cfg["arms"]:
        for seed in a.seeds if a.seeds is not None else (cfg["seeds"][:1] if a.smoke else cfg["seeds"]):
            train, evaluate, out = commands(cfg, arm, seed, a.smoke)
            if out.exists() and not a.smoke:
                print(f"skip {out.name} (done)")
                continue
            for cmd in (train, evaluate):
                print(" ".join(cmd))
                if not a.dry_run:
                    subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
