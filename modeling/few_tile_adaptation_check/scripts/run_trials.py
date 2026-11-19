"""Pretrain-then-fine-tune trials for the YOLO11s solar-panel detector. Idempotent: finished steps are skipped.

    python scripts/run_trials.py --dry-run
    python scripts/run_trials.py --size f25                 # all arms on 25% of the Freetown train tiles
    python scripts/run_trials.py --size f10 --arms coco_lr1e-3 gradual
    python scripts/run_trials.py --size f25 --seeds 1 2 --arms freeze10    # extra seeds for the arms worth a second look
    python scripts/run_trials.py --summarize

Question: does the weak result of the first pass (pretrainA then Freetown, no gain over COCO) come from fine-tuning the whole model at a high
learning rate? The first pass fine-tuned everything and its best epoch was epoch 1 (the weights got worse with more training).
Note on the learning rate: `optimizer=auto` in Ultralytics ignores lr0 and picks AdamW lr 0.002 for runs this short, so
every earlier trial used AdamW 0.002. Here the optimizer is set to AdamW explicitly, so lr0 really applies.

All runs: YOLO11s, 320 px, batch 16, the augmentation of configs/yolo11s_baseline.yaml `train_base`, AdamW, cosine schedule.
Arms (start weights, layers trained, learning rate):
  coco_lr2e-3   COCO weights, all layers, 2e-3              the first-pass / v1 recipe rerun with explicit AdamW, for seed-matched comparison
  coco_lr1e-3   COCO weights, all layers, 1e-3              control: is it the learning rate or the pretraining?
  full_lr1e-3   pretrainA weights, all layers, 1e-3         first-pass recipe with a lower learning rate
  freeze10      pretrainA weights, backbone (layers 0-9) frozen, 1e-3   head and neck learn, features stay
  gradual       pretrainA weights, three phases from the last layers backwards:
                  p1 head only (layers 0-22 frozen) 1e-3, 8 epochs; p2 neck + head (0-10 frozen) 5e-4, 10 epochs; p3 everything 2e-4, 12 epochs
First-pass references (seed 0, AdamW 0.002, all layers): reports/reference/eval_v2_base_*.json (COCO) and eval_v2_ft_*.json (pretrainA).
Scores: Freetown test, protocol of EVALUATION_PROTOCOL.md (confidence chosen on validation), zoom z21 to z18.
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIZES = {"f10": "data/yolo_freetown_f10", "f25": "data/yolo_freetown_f25", "f100": "data/yolo_freetown"}
FREETOWN = "data/yolo_freetown"
PRETRAIN = "weights/pretrainA_best.pt"
COMMON = ["epochs=40", "batch=16", "patience=10", "workers=4", "optimizer=AdamW"]
# arm -> (start weights, phases); phase = (name suffix, epochs or None for the common 40, extra --set items)
ARMS = {
    "coco_lr2e-3": ("yolo11s.pt", [("", None, ["lr0=0.002"])]),
    "coco_lr1e-3": ("yolo11s.pt", [("", None, ["lr0=0.001"])]),
    "full_lr1e-3": (PRETRAIN, [("", None, ["lr0=0.001"])]),
    "freeze10": (PRETRAIN, [("", None, ["lr0=0.001", "freeze=10"])]),
    "gradual": (PRETRAIN, [("_p1", 8, ["lr0=0.001", "freeze=23"]), ("_p2", 10, ["lr0=0.0005", "freeze=11"]), ("_p3", 12, ["lr0=0.0002"])]),
}
REFERENCE = {  # label, file in reports/reference
    "f10": [("COCO, all layers, AdamW 2e-3 (first pass)", "eval_v2_base_f10.json"), ("pretrainA, all layers, AdamW 2e-3 (first pass)", "eval_v2_ft_f10.json")],
    "f25": [("COCO, all layers, AdamW 2e-3 (first pass)", "eval_v2_base_f25.json"), ("pretrainA, all layers, AdamW 2e-3 (first pass)", "eval_v2_ft_f25.json")],
    "f100": [("COCO, all layers, AdamW 2e-3 (v1)", "yolo11s_coco_seed0_320.json"), ("pretrainA, all layers, AdamW 2e-3 (first pass)", "eval_v2_ft_f100.json")],
}


def report(name: str) -> Path:
    return ROOT / "reports" / f"eval_{name}.json"


def trained(pname: str) -> bool:
    """A phase counts as finished only after train_yolo.py returned 0 (best.pt alone appears after the first improving epoch)."""
    return (ROOT / "runs" / pname / "train_complete").exists()


def mark_trained(pname: str) -> None:
    (ROOT / "runs" / pname / "train_complete").write_text("finished", encoding="utf-8")


def check_inputs(*files: str) -> None:
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit(f"missing {missing}: place the pretrained checkpoint in weights/ and the COCO weights yolo11s.pt in the project folder (see the README)")


def run_name(arm: str, size: str, seed: int) -> str:
    return f"{arm}_{size}_s{seed}"


def steps(arms, size: str, seeds, dry: bool) -> None:
    if not dry:
        check_inputs(PRETRAIN, "yolo11s.pt")
    for arm in arms:
        start, phases = ARMS[arm]
        for seed in seeds:
            name = run_name(arm, size, seed)
            if report(name).exists():  # scored runs are finished
                continue
            weights, cmds = start, []
            for suffix, epochs, extra in phases:
                pname = name + suffix
                if not trained(pname):
                    sets = list(COMMON)
                    if epochs:  # short phases: no early stop, one warm-up epoch so the warm-up does not eat the phase
                        sets = [s for s in sets if not s.startswith(("epochs=", "patience="))] + [f"epochs={epochs}", "patience=100", "warmup_epochs=1"]
                    cmds.append([sys.executable, "scripts/train_yolo.py", "--regime", "base", "--data", f"{SIZES[size]}/dataset.yaml", "--weights", weights,
                                 "--name", pname, "--imgsz", "320", "--set", *sets, f"seed={seed}", *extra])
                weights = f"runs/{pname}/weights/best.pt"
            if not report(name).exists():
                cmds.append([sys.executable, "scripts/evaluate_yolo.py", "--weights", weights, "--data-dir", FREETOWN, "--out", str(report(name))])
            for cmd in cmds:
                print(" ".join(cmd), flush=True)
                if not dry:
                    if subprocess.run(cmd, cwd=ROOT).returncode:
                        raise SystemExit(f"step failed: {' '.join(cmd[1:])} (see the message above)")
                    if cmd[1] == "scripts/train_yolo.py":
                        mark_trained(cmd[cmd.index("--name") + 1])


def row(label: str, r: dict) -> str:
    z = r["test"]["z21"]
    c, rs = z["at_conf"], z["recall_by_size"]
    return (f"| {label} | {r['val']['z21']['ap50']:.3f} | {r['val_at_native']['f1']:.3f} | {z['ap50']:.3f} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.3f} | {rs['<16px']['recall']:.2f} | "
            f"{rs['16-32px']['recall']:.2f} | {r['test']['z19']['ap50']:.3f} | {r['test']['z18']['ap50']:.3f} |")


def summarize() -> None:
    summary = {}
    for size in SIZES:
        runs = {arm: [(s, json.loads(report(run_name(arm, size, s)).read_text(encoding="utf-8"))) for s in range(3) if report(run_name(arm, size, s)).exists()] for arm in ARMS}
        if not any(runs.values()):
            continue
        print(f"\n### Freetown {size[1:]}% of the train tiles\n")
        print("| Run | val AP50 | val F1 | AP50 | P | R | F1 | R <16 | R 16-32 | AP50 z19 | AP50 z18 |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for label, f in REFERENCE[size]:
            p = ROOT / "reports" / "reference" / f
            if p.exists():
                print(row(label + ", seed 0", json.loads(p.read_text(encoding="utf-8"))))
        for arm, items in runs.items():
            for s, r in items:
                print(row(f"{arm}, seed {s}", r))
            if len(items) > 1:
                f1 = [r["test"]["z21"]["at_conf"]["f1"] for _, r in items]
                ap = [r["test"]["z21"]["ap50"] for _, r in items]
                vap = [r["val"]["z21"]["ap50"] for _, r in items]
                vf1 = [r["val_at_native"]["f1"] for _, r in items]
                print(f"| *{arm} mean of {len(items)}* | {statistics.mean(vap):.3f} | {statistics.mean(vf1):.3f} | {statistics.mean(ap):.3f} | | | {statistics.mean(f1):.3f} | | | | |")
            summary.setdefault(size, {})[arm] = {str(s): {"val_ap50": r["val"]["z21"]["ap50"], "val_f1": r["val_at_native"]["f1"],
                                                       "ap50": r["test"]["z21"]["ap50"], "f1": r["test"]["z21"]["at_conf"]["f1"]} for s, r in items}
    (ROOT / "reports" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=list(SIZES), default="f25")
    ap.add_argument("--arms", nargs="*", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    steps(a.arms, a.size, a.seeds, a.dry_run)


if __name__ == "__main__":
    main()
