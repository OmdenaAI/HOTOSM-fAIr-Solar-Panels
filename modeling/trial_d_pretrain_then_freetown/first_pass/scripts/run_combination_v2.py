"""v2 combination experiment: pretrain on the combined non-Freetown set, then fine-tune on Freetown; compare with COCO starts.

    python scripts/run_combination_v2.py --dry-run
    python scripts/run_combination_v2.py            # runs every missing step in order, skipping finished ones
    python scripts/run_combination_v2.py --summarize

Steps (YOLO11s, 320 px, seed 0, same recipe everywhere so only the starting weights and the Freetown data size differ):
  pretrainA          COCO -> data/yolo_pretrain_A (Kakuma merged 0.5 m, PV01, Queens); also scored on Freetown test with no Freetown training
  ft_f10/f25/f100    pretrainA weights -> Freetown 10% / 25% / 100% of the train tiles
  base_f10/f25       COCO weights      -> Freetown 10% / 25%   (f100 is the existing abl_coco_yolo11s_s0 run)
Scores: Freetown test, protocol of EVALUATION_PROTOCOL.md (confidence chosen on validation).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREETOWN = "data/yolo_freetown"
PRETRAIN_WEIGHTS = "runs/v2_pretrainA/weights/best.pt"
STEPS = [  # name, start weights, data yaml
    ("v2_pretrainA", "yolo11s.pt", "data/yolo_pretrain_A/dataset.yaml"),
    ("v2_ft_f10", PRETRAIN_WEIGHTS, "data/yolo_freetown_f10/dataset.yaml"),
    ("v2_base_f10", "yolo11s.pt", "data/yolo_freetown_f10/dataset.yaml"),
    ("v2_ft_f25", PRETRAIN_WEIGHTS, "data/yolo_freetown_f25/dataset.yaml"),
    ("v2_base_f25", "yolo11s.pt", "data/yolo_freetown_f25/dataset.yaml"),
    ("v2_ft_f100", PRETRAIN_WEIGHTS, f"{FREETOWN}/dataset.yaml"),
]


def report(name: str) -> Path:
    return ROOT / "reports" / f"eval_{name}.json"


def evaluate_cmd(name: str, weights: str, tag: str | None = None) -> list[str]:
    return [sys.executable, "scripts/evaluate_yolo.py", "--weights", weights, "--data-dir", FREETOWN, "--imgsz", "320",
            "--out", str(report(tag or name))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    for name, weights, data in STEPS:
        cmds = []
        if not (ROOT / "runs" / name / "weights" / "best.pt").exists():
            cmds.append([sys.executable, "scripts/train_yolo.py", "--regime", "base", "--data", data, "--weights", weights, "--name", name,
                         "--imgsz", "320", "--set", "epochs=40", "batch=16", "patience=10", "seed=0", "workers=4"])
        if not report(name).exists():
            cmds.append(evaluate_cmd(name, f"runs/{name}/weights/best.pt"))
        if name == "v2_pretrainA" and not report("v2_pretrainA_on_freetown_zeroshot").exists():
            cmds.append(evaluate_cmd(name, f"runs/{name}/weights/best.pt", "v2_pretrainA_on_freetown_zeroshot"))
        for cmd in cmds:
            print(" ".join(cmd), flush=True)
            if not a.dry_run:
                subprocess.run(cmd, check=True, cwd=ROOT)


def summarize() -> None:
    rows = [
        ("COCO -> Freetown 10%", "v2_base_f10"), ("pretrainA -> Freetown 10%", "v2_ft_f10"),
        ("COCO -> Freetown 25%", "v2_base_f25"), ("pretrainA -> Freetown 25%", "v2_ft_f25"),
        ("COCO -> Freetown 100% (base model)", "abl_coco_yolo11s_s0"), ("pretrainA -> Freetown 100%", "v2_ft_f100"),
        ("pretrainA, no Freetown (zero-shot)", "v2_pretrainA_on_freetown_zeroshot"),
    ]
    print(f"{'run':<38}{'AP50 z21':>9}{'F1 z21':>8}{'R<16px':>8}{'R16-32':>8}{'AP50 z19':>9}{'AP50 z18':>9}")
    for label, name in rows:
        p = report(name)
        if not p.exists():
            print(f"{label:<38}(not run)")
            continue
        t = json.loads(p.read_text(encoding="utf-8"))["test"]
        z = t["z21"]
        print(f"{label:<38}{z['ap50']:>9.3f}{z['at_conf']['f1']:>8.3f}{z['recall_by_size']['<16px']['recall']:>8.2f}"
              f"{z['recall_by_size']['16-32px']['recall']:>8.2f}{t['z19']['ap50']:>9.3f}{t['z18']['ap50']:>9.3f}")


if __name__ == "__main__":
    main()
