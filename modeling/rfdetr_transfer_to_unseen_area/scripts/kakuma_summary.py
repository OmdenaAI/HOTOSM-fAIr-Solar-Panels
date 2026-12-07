"""Comparison table of the Kakuma transfer check from the per-start, per-split reports (no GPU).

    python scripts/kakuma_summary.py --reports reports/kakuma --out reports/kakuma/kakuma_summary.json --md reports/kakuma/kakuma_summary.md

Reads eval_<start>_<split>.json for the six starts (three checkpoints zero-shot, two fine-tuned, the COCO-start
reference) on the three splits, and writes two tables: mean over the splits with the range in brackets, and every split
on its own (confidence chosen on the split's validation tiles, validation and test AP50 and F1, false-positive boxes on
the empty test tiles), then the split sizes (training counts from manifest_<split>.json next to the reports, written by
the run script; validation and test counts from the reports). Native zoom only: the Kakuma tiles are scored at their own zoom. A start whose three reports are
not all present is listed as missing and left out of the tables.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ["s0", "s1", "s2"]
STARTS = [
    ("zs_client_s", "RF-DETR-S client checkpoint, zero-shot"),
    ("zs_hardneg_s", "RF-DETR-S hard-negative fine-tune, zero-shot"),
    ("zs_n384", "RF-DETR-N 384, zero-shot"),
    ("ft_hardneg_s", "RF-DETR-S hard-negative fine-tune, 10 epochs on the split"),
    ("ft_n384", "RF-DETR-N 384, 10 epochs on the split"),
    ("ft_coco_s", "RF-DETR-S from the COCO base, client recipe on the split"),
]
COLS = [("val_ap50", lambda r: r["val"]["z21"]["ap50"]), ("val_f1", lambda r: r["val"]["z21"]["at_conf"]["f1"]),
        ("test_ap50", lambda r: r["test"]["z21"]["ap50"]), ("test_f1", lambda r: r["test"]["z21"]["at_conf"]["f1"]),
        ("test_fp_boxes", lambda r: r["test"]["z21"]["negatives"]["fp"])]


def mean_range(values: list[float]) -> dict:
    return dict(mean=statistics.fmean(values), min=min(values), max=max(values))


def summarise(reports_dir: Path, data_root: Path | None = None) -> dict:
    out = dict(splits={}, starts={}, missing=[])
    for key, name in STARTS:
        paths = [reports_dir / f"eval_{key}_{s}.json" for s in SPLITS]
        if not all(p.exists() for p in paths):
            out["missing"].append(key)
            continue
        reps = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        per_split = {}
        for s, r in zip(SPLITS, reps):
            per_split[s] = dict(conf=r["conf_chosen_on_val"], **{c: f(r) for c, f in COLS})
            counts = dict(val_tiles=r["splits"]["val"]["tiles"], test_tiles=r["splits"]["test"]["tiles"],
                          test_positive_tiles=r["splits"]["test"]["positive_tiles"], test_boxes=r["splits"]["test"]["boxes"],
                          neg_scale=r["splits"]["test"]["neg_scale"])
            seen = out["splits"].setdefault(s, dict(counts))
            if {k: seen[k] for k in counts} != counts:  # every start of a split must have been scored on the same tiles
                raise SystemExit(f"{paths[SPLITS.index(s)].name}: split counts {counts} differ from the other reports of {s} "
                                 f"{ {k: seen[k] for k in counts} }; the reports were not scored on the same split")
        out["starts"][key] = dict(name=name, model=reps[0]["model"], per_split=per_split,
                                  over_splits={c: mean_range([per_split[s][c] for s in SPLITS]) for c, _ in COLS})
    for s in SPLITS:  # training counts come from the split's manifest: the copy kept with the reports, else the converted split
        candidates = [reports_dir / f"manifest_{s}.json", (data_root or ROOT / "data") / f"coco_kakuma_{s}" / "manifest.json"]
        mp = next((c for c in candidates if c.exists()), candidates[0])
        if s in out["splits"] and mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))["splits"]["train"]
            out["splits"][s].update(train_tiles=m["positives"] + m["negatives"], train_positive_tiles=m["positives"], train_boxes=m["boxes"])
    return out


def markdown(summary: dict) -> str:
    def mr(d, nd=3):
        return f"{d['mean']:.{nd}f} ({d['min']:.{nd}f} to {d['max']:.{nd}f})"
    lines = ["| Start | val AP50 | val F1 | test AP50 | test F1 | test FP boxes |", "|---|---|---|---|---|---|"]
    for key, _ in STARTS:
        st = summary["starts"].get(key)
        if st:
            o = st["over_splits"]
            lines.append(f"| {st['name']} | {mr(o['val_ap50'])} | {mr(o['val_f1'])} | {mr(o['test_ap50'])} | {mr(o['test_f1'])} | {o['test_fp_boxes']['mean']:.1f} |")
    lines += ["", "| Start | split | conf | val AP50 | val F1 | test AP50 | test F1 | test FP boxes |", "|---|---|---|---|---|---|---|---|"]
    for key, _ in STARTS:
        st = summary["starts"].get(key)
        if st:
            for s in SPLITS:
                r = st["per_split"][s]
                lines.append(f"| {st['name']} | {s} | {r['conf']} | {r['val_ap50']:.3f} | {r['val_f1']:.3f} | {r['test_ap50']:.3f} | {r['test_f1']:.3f} | {r['test_fp_boxes']} |")
    lines += ["", "| Split | training tiles (with panels, boxes) | validation tiles | test tiles | test tiles with panels | test boxes |", "|---|---|---|---|---|---|"]
    for s, d in summary["splits"].items():
        tr = f"{d['train_tiles']} ({d['train_positive_tiles']}, {d['train_boxes']})" if "train_tiles" in d else "n/a (converted split not present)"
        lines.append(f"| {s} | {tr} | {d['val_tiles']} | {d['test_tiles']} | {d['test_positive_tiles']} | {d['test_boxes']} |")
    if summary["missing"]:
        lines += ["", "Missing (not all three split reports present): " + ", ".join(summary["missing"])]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=ROOT / "reports" / "kakuma")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "kakuma" / "kakuma_summary.json")
    ap.add_argument("--md", type=Path, default=ROOT / "reports" / "kakuma" / "kakuma_summary.md")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data",
                    help="holds coco_kakuma_<split>/manifest.json for the training counts when reports/kakuma/manifest_<split>.json is absent")
    a = ap.parse_args()
    if not a.reports.is_dir() or not any(a.reports.glob("eval_*_s0.json")):
        ap.error(f"no Kakuma reports (eval_<start>_<split>.json) in {a.reports}; run scripts/run_kakuma_transfer.sh first")
    summary = summarise(a.reports, a.data_root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = markdown(summary)
    a.md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
