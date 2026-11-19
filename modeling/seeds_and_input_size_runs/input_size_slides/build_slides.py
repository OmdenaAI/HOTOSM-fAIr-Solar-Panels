"""Short deck on the YOLO11s input-size trials (256, 320, 416, 640 px): sample predictions, charts, table, conclusion.

    python input_size_slides/build_slides.py figures    # charts and prediction grid (ultralytics environment)
    python input_size_slides/build_slides.py deck       # the pptx (python-pptx)

Reads reports/ and runs/ of this folder and writes input_size_slides/figures/*.png and YOLO11s_input_size.pptx.
Predictions: seed 0 of each size at confidence 0.5, drawn on three Freetown test tiles.
"""

import json
import statistics
from pathlib import Path

try:  # figures stage only; the deck stage runs where python-pptx is installed
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
except ImportError:
    plt = Image = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE, INK, GREY = "#14213D", "#1B8A7A", "#E8A317", "#222222", "#8A8F98"
SIZES = [256, 320, 416, 640]
WEIGHTS = {256: "runs/yolo11s_s0_256/weights/best.pt", 320: "weights/yolo11s_coco_seed0_320_best.pt",
           416: "runs/yolo11s_s0_416/weights/best.pt", 640: "runs/yolo11s_s0_640/weights/best.pt"}
TILES = ["OAM-971260-999036-21", "OAM-971184-998900-21", "OAM-971279-998944-21"]
TRAIN_MIN = {256: 40, 320: 58, 416: 89, 640: 200}
CANDIDATES = {256: 1344, 320: 2100, 416: 3549, 640: 8400}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def reports():
    ref = ROOT / "reports" / "reference" / "yolo11s_coco_seed0_320.json"
    runs = {
        256: [ROOT / "reports/eval_yolo11s_s0_256.json"],
        320: [ref, ROOT / "reports/eval_yolo11s_s1_320.json", ROOT / "reports/eval_yolo11s_s2_320.json"],
        416: [ROOT / f"reports/eval_yolo11s_s{s}_416.json" for s in range(3)],
        640: [ROOT / "reports/eval_yolo11s_s0_640.json"],
    }
    out = {}
    for size, paths in runs.items():
        rows = []
        for p in paths:
            r = load(p)
            z = r["test"]["z21"]
            c, rs = z["at_conf"], z["recall_by_size"]
            v, vc = r["val"]["z21"], r["val_at_native"]
            rows.append(dict(ap50=z["ap50"], p=c["precision"], r=c["recall"], f1=c["f1"], r16=rs["<16px"]["recall"], r1632=rs["16-32px"]["recall"],
                             fp=z["negatives"]["fp_per_km2"], z19=r["test"]["z19"]["ap50"], z18=r["test"]["z18"]["ap50"],
                             val_ap50=v["ap50"], val_p=vc["precision"], val_r=vc["recall"], val_f1=vc["f1"],
                             val_r16=v["recall_by_size"]["<16px"]["recall"], val_z18=r["val"]["z18"]["ap50"]))
        out[size] = rows
    return out


def agg(rows, k):
    v = [r[k] for r in rows]
    return statistics.mean(v), min(v), max(v)


def predictions():
    from ultralytics import YOLO
    from PIL import ImageDraw

    imgdir = ROOT / "data" / "yolo_freetown"
    outs = {}
    for size in SIZES:
        model = YOLO(str(ROOT / WEIGHTS[size]))
        for t in TILES:
            im = Image.open(imgdir / "images" / "test" / f"{t}.png").convert("RGB").resize((512, 512))
            d = ImageDraw.Draw(im)
            for line in (imgdir / "labels" / "test" / f"{t}.txt").read_text().split("\n"):  # HOT labels, green
                if line.strip():
                    _, x, y, w, h = map(float, line.split()[:5])
                    d.rectangle([(x - w / 2) * 512, (y - h / 2) * 512, (x + w / 2) * 512, (y + h / 2) * 512], outline="#22cc55", width=2)
            res = model.predict(str(imgdir / "images" / "test" / f"{t}.png"), imgsz=size, conf=0.5, iou=0.5, verbose=False)[0]
            for b in res.boxes.xyxyn.tolist():  # model, red
                x0, y0, x1, y1 = [v * 512 for v in b]
                d.rectangle([x0, y0, x1, y1], outline="#ee2222", width=2)
            outs[(size, t)] = im
    fig, axes = plt.subplots(len(TILES), len(SIZES), figsize=(12, 9.2))
    for j, size in enumerate(SIZES):
        for i, t in enumerate(TILES):
            ax = axes[i][j]
            ax.imshow(outs[(size, t)])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{size} px", fontsize=15, fontweight="bold", color=NAVY)
    plt.tight_layout(pad=0.4)
    plt.savefig(FIG / "predictions_by_size.png", dpi=110)
    plt.close()


def charts(data):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (k, title) in zip(axes, [("ap50", "AP50"), ("f1", "F1 at validation threshold"), ("z18", "AP50 at zoom z18")]):
        m = [agg(data[s], k) for s in SIZES]
        cols = [TEAL if s == 320 else GREY for s in SIZES]
        ax.bar([str(s) for s in SIZES], [x[0] for x in m], color=cols, yerr=[[x[0] - x[1] for x in m], [x[2] - x[0] for x in m]], capsize=4, ecolor=INK)
        for i, x in enumerate(m):
            ax.text(i, x[2] + 0.015, f"{x[0]:.2f}" if k != "f1" else f"{x[0]:.3f}", ha="center", fontsize=11, color=INK)
        ax.set_title(title, fontsize=13, color=NAVY, fontweight="bold")
        ax.set_ylim(0, max(x[2] for x in m) + 0.12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("input size (px)")
    plt.tight_layout()
    plt.savefig(FIG / "metrics_by_size.png", dpi=130)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    x = range(len(SIZES))
    for ax, ks, labels, title in [(axes[0], ["r16", "r1632"], ["< 16 px", "16 to 32 px"], "Recall by panel size"), (axes[1], ["p", "r"], ["Precision", "Recall"], "Precision and recall")]:
        w = 0.38
        for n, (k, lab, col) in enumerate(zip(ks, labels, [ORANGE, TEAL])):
            vals = [agg(data[s], k)[0] for s in SIZES]
            ax.bar([i + (n - 0.5) * w for i in x], vals, w, label=lab, color=col)
            for i, v in enumerate(vals):
                ax.text(i + (n - 0.5) * w, v + 0.012, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=13, color=NAVY, fontweight="bold")
        ax.legend(frameon=False, ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("input size (px)")
    plt.tight_layout()
    plt.savefig(FIG / "recall_by_size.png", dpi=130)
    plt.close()


def build(data):
    try:
        from pptx import Presentation
    except ImportError:
        raise SystemExit("python-pptx is not installed (see requirements.txt)")
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    def rgb(h):
        return RGBColor.from_string(h.lstrip("#"))

    def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, p in enumerate(paras if isinstance(paras, list) else [paras]):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = align
            para.space_after = Pt(6)
            r = para.add_run()
            r.text = p
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, rgb(color)
            r.font.name = "Calibri"

    def slide(title):
        s = prs.slides.add_slide(blank)
        text(s, 0.6, 0.35, 12.2, 0.9, title, size=28, color=NAVY, bold=True)
        text(s, 0.6, 7.05, 12.0, 0.3, "YOLO11s input-size trials | Omdena x HOT fAIr | Freetown validation and test splits", size=10, color=GREY)
        return s

    def table(s, x, y, w, rows, colw, size=13):
        t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.42 * len(rows))).table
        for j, cw in enumerate(colw):
            t.columns[j].width = Inches(cw)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.text = str(v)
                para = c.text_frame.paragraphs[0]
                para.font.size, para.font.name = Pt(size), "Calibri"
                para.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                if i == 0:
                    c.fill.solid()
                    c.fill.fore_color.rgb = rgb(NAVY)
                    para.font.color.rgb, para.font.bold = rgb("#FFFFFF"), True
                else:
                    c.fill.solid()
                    c.fill.fore_color.rgb = rgb("#E3F3F0" if rows[i][0].startswith("320") else "#F5F6F8")
                    para.font.color.rgb = rgb(INK)

    s = prs.slides.add_slide(blank)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY)
    text(s, 0.8, 2.3, 11.5, 1.2, "YOLO11s input size: 256, 320, 416, 640 px", size=40, color="#FFFFFF", bold=True)
    text(s, 0.8, 3.7, 11.5, 1.0, "Solar-panel detection on the Freetown benchmark. Same model, same recipe; only the input size changes.", size=20, color="#C9D3E3")

    s = slide("What we tested")
    text(s, 0.6, 1.4, 6.2, 4.8, [
        "Model: YOLO11s from COCO weights, 40 epochs, batch 16 (batch 8 at 640 px: it does not fit in 6 GB otherwise).",
        "Data: 256 px Freetown tiles (HOT labels). Confidence and input size are chosen on the validation split; the test split is scored once afterwards.",
        "Only the input size changes. The tile is 256 px, so 320, 416 and 640 px upsample it by 1.25, 1.6 and 2.5 times.",
        "320 px: 3 seeds. 416 px: 3 seeds. 256 and 640 px: 1 seed each.",
    ], size=17)
    table(s, 7.2, 1.5, 5.6, [["Input", "Candidates", "Train time"]] + [[f"{sz} px", f"{CANDIDATES[sz]:,}", f"{TRAIN_MIN[sz]} min" if TRAIN_MIN[sz] < 100 else f"{TRAIN_MIN[sz] / 60:.1f} h"] for sz in SIZES], [1.6, 2.0, 2.0], size=15)
    text(s, 7.2, 4.0, 5.6, 1.6, "Candidates = boxes the network outputs per tile before confidence and NMS filtering.", size=13, color=GREY)

    s = slide("What the model sees: predictions by input size")
    s.shapes.add_picture(str(FIG / "predictions_by_size.png"), Inches(2.2), Inches(1.15), height=Inches(5.8))
    text(s, 10.1, 2.2, 2.9, 2.0, ["Green: HOT labels", "Red: model boxes at confidence 0.5", "Seed 0 of each size"], size=14, color=GREY)

    s = slide("Selection on validation")
    rows = [["Input", "AP50", "P", "R", "F1", "R <16 px", "AP50 z18"]]
    for sz in SIZES:
        d = data[sz]
        a = lambda k: agg(d, k)[0]
        rows.append([f"{sz} px ({len(d)} seed{'s' if len(d) > 1 else ''})", f"{a('val_ap50'):.3f}", f"{a('val_p'):.2f}", f"{a('val_r'):.2f}", f"{a('val_f1'):.3f}", f"{a('val_r16'):.2f}", f"{a('val_z18'):.3f}"])
    table(s, 0.6, 1.5, 12.1, rows, [3.0, 1.4, 1.2, 1.2, 1.4, 1.6, 1.6], size=15)
    text(s, 0.6, 4.2, 12.1, 2.4, ["Validation split, native zoom unless marked; mean over seeds. The input size is chosen here, before the test split is scored.",
                                   "320 px has the best F1 at every seed (0.669 to 0.686; at most 0.645 for 416 px) and is level with 416 px at zoom z18 (0.261 against 0.275, inside the seed spread).",
                                   "Larger inputs find more small panels on validation too (0.15 at 416 px, 0.19 at 640 px against 0.09) at the cost of precision."], size=15, color=GREY)

    s = slide("Test split, scored once after the choice: AP50, F1 and zoom robustness")
    s.shapes.add_picture(str(FIG / "metrics_by_size.png"), Inches(0.6), Inches(1.3), width=Inches(12.1))
    text(s, 0.6, 5.5, 12.1, 1.4, ["Bars: mean over seeds; whiskers: min to max (single seed at 256 and 640 px, so no whisker).",
                                   "On test, 320 px has the best AP50 and the best zoom z18 score; F1 is within the seed spread of 416 px and 640 px."], size=15)

    s = slide("Test split: small panels and the precision / recall trade-off")
    s.shapes.add_picture(str(FIG / "recall_by_size.png"), Inches(0.6), Inches(1.3), width=Inches(12.1))
    text(s, 0.6, 5.5, 12.1, 1.4, ["Larger input finds more small panels (recall under 16 px: 0.01 at 256 px, 0.14 at 640 px) but precision falls.",
                                   "Even at 640 px most panels under 16 px are missed."], size=15)

    s = slide("Numbers: test split, scored once after the choice")
    rows = [["Input", "AP50", "P", "R", "F1", "R <16 px", "FP/km2", "AP50 z18"]]
    for sz in SIZES:
        d = data[sz]
        a = lambda k: agg(d, k)[0]
        rows.append([f"{sz} px ({len(d)} seed{'s' if len(d) > 1 else ''})", f"{a('ap50'):.3f}", f"{a('p'):.2f}", f"{a('r'):.2f}", f"{a('f1'):.3f}", f"{a('r16'):.2f}", f"{a('fp'):.0f}", f"{a('z18'):.3f}"])
    table(s, 0.6, 1.5, 12.1, rows, [3.0, 1.3, 1.1, 1.1, 1.3, 1.5, 1.3, 1.5], size=15)
    text(s, 0.6, 4.2, 12.1, 2.4, ["Seed-to-seed spread at 320 px is about 0.03 in AP50 and F1, so differences smaller than that are not real.",
                                   "256 px and 640 px are single runs; 640 px also used batch 8."], size=15, color=GREY)

    s = slide("Conclusion")
    text(s, 0.6, 1.4, 12.1, 5.2, [
        "Keep 320 px as the v1 input size, chosen on validation: best F1 at every seed, level with 416 px at zoom z18. On test, scored once afterwards: AP50 0.848 mean, best zoom z18 (0.386); 1 hour to train, small ONNX output (2,100 candidates).",
        "256 px (native size) is cheaper but loses recall: F1 0.679, panels of 16 to 32 px drop to 0.40 recall.",
        "416 px does not help on average (AP50 0.839, F1 0.727) and varies more between seeds.",
        "640 px finds the most small panels (recall under 16 px 0.14) but has the lowest precision and collapses on zoomed-out imagery (z18 AP50 0.256); 3.3 hours to train.",
        "Small panels need a different fix than input size (tiling, small-object loss, or a different detector).",
    ], size=18)
    prs.save(HERE / "YOLO11s_input_size.pptx")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Rebuild the input-size figures (needs ultralytics and the run checkpoints) and the deck (needs python-pptx).")
    ap.add_argument("stage", nargs="?", choices=["all", "figures", "deck"], default="all",
                    help="figures: charts and prediction strips only; deck: the pptx from the existing figures; all: both")
    a = ap.parse_args()
    data = reports()
    if a.stage in ("all", "figures"):
        missing = [w for w in WEIGHTS.values() if not (ROOT / w).is_file()]
        if missing:
            raise SystemExit("the prediction strips need every checkpoint; missing: " + ", ".join(missing))
        charts(data)
        predictions()
    if a.stage in ("all", "deck"):
        build(data)
        print("done", HERE / "YOLO11s_input_size.pptx")
