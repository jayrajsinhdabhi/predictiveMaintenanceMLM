"""Build the 10-minute presentation (Maintenance_Presentation.pptx) from the saved results.

Numbers are read from maintenance_results/ (the same CSVs the report uses). Run after
run_all.py:

    py make_presentation.py
"""
import csv

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.common import RESULTS, ROOT

OUT = ROOT / "Maintenance_Presentation.pptx"
FIG = RESULTS / "figures"

TEAL = RGBColor(0x1F, 0x6F, 0x78)
ORANGE = RGBColor(0xC8, 0x55, 0x3D)
DARK = RGBColor(0x22, 0x22, 0x22)
LIGHT = RGBColor(0xE8, 0xEE, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def read_csv(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def f2(value):
    return f"{float(value):.2f}"


# ---------------------------------------------------------------- data
classify = {r["model"]: r for r in read_csv("cmapss_classification.csv")}
leads = {r["model"]: r for r in read_csv("cmapss_leadtime.csv")}
improved = read_csv("improved_results.csv")
splits = {(r["version"], r["dataset"]): r for r in read_csv("split_summary.csv")}
RF, LR = "Random forest", "Logistic regression"
CURRENT, IMPROVED = "Current (FD001 only, threshold 0.5)", "Improved (both datasets, tuned)"
PLAIN_6 = "FD001 only, 6 regimes"
main = {(r["version"], r["dataset"]): r for r in improved}

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- helpers
def new_slide(title, note=""):
    slide = prs.slides.add_slide(BLANK)
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = TEAL
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.3), Inches(12.1), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    if note:
        slide.notes_slide.notes_text_frame.text = note
    return slide


def bullets(slide, items, left, top, width, height, size=20):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "\u2022 " + item
        p.font.size = Pt(size)
        p.font.color.rgb = DARK
        p.space_after = Pt(12)
    return box


def picture(slide, name, left, top, max_w, max_h):
    """Place a figure at the largest size that fits the box, keeping its proportions."""
    path = FIG / name
    with Image.open(path) as im:
        w, h = im.size
    width = min(max_w, max_h * w / h)
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def table(slide, header, rows, left, top, width, col_widths, size=18):
    shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top),
                                   Inches(width), Inches(0.5 * (len(rows) + 1)))
    t = shape.table
    for c, text in enumerate(header):
        cell = t.cell(0, c)
        cell.text = text
        cell.fill.solid()
        cell.fill.fore_color.rgb = TEAL
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if r % 2 else WHITE
    for r in range(len(rows) + 1):
        for c in range(len(header)):
            cell = t.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.bold = r == 0
                p.font.color.rgb = WHITE if r == 0 else DARK
                p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
    for i, w in enumerate(col_widths):
        t.columns[i].width = Inches(w)
    return shape


def callout(slide, text, left, top, width, height):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = TEAL
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(20)
    p.font.color.rgb = DARK
    p.alignment = PP_ALIGN.CENTER
    return shape


# ---------------------------------------------------------------- slides (about one minute each)

# 1. Title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = TEAL
bg.line.fill.background()
box = s.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(3.5))
tf = box.text_frame
tf.word_wrap = True
lines = [("Predicting Jet Engine Failures from Sensor Data", 40, True),
         ("Remaining useful life and early warning on NASA C-MAPSS", 24, False),
         ("", 16, False),
         ("ENGI37926 Engineering Artificial Intelligence: Group Project", 20, False),
         ("Neelkumar Patel, Jayrajsinh Dabhi and Namankumar", 20, False),
         ("November 30, 2026", 18, False)]
for i, (text, size, bold) in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = WHITE
s.notes_slide.notes_text_frame.text = "Introduce the topic and the two of us. About 30 seconds."

# 2. Problem
s = new_slide("The problem",
              "Explain why a warning must come early and be trustworthy. About one minute.")
bullets(s, [
    "Unplanned jet engine failures are costly and unsafe",
    "Goal: warn before failure, early enough to plan a repair",
    "Two questions: how many cycles are left (RUL)? Will the engine fail within 30 cycles?",
    "We judge the model on three things:",
], 0.6, 1.6, 12.0, 3.0, size=22)
table(s, ["Measure", "What it means"],
      [["Recall", "Share of failures the model caught"],
       ["Precision", "Share of warnings that were right"],
       ["Lead time", "Cycles of notice from the first warning to failure"]],
      0.6, 4.6, 12.0, [3.0, 9.0], size=20)

# 3. Data and split
s = new_slide("Data and how we tested it",
              "Stress that the held-out engines are never seen in training. About one minute.")
bullets(s, [
    "NASA C-MAPSS: simulated turbofan engines, run to failure",
    "FD001: 1 operating condition, 100 engines",
    "FD002: 6 operating conditions, 260 engines",
    "Split by engine: 80% to fit, 20% held out",
    "No engine is in both sets",
], 0.6, 1.6, 5.6, 5.2, size=20)
picture(s, "fig1_engine_example.png", 6.5, 1.8, 6.4, 4.8)

# 4. How the model works
s = new_slide("How the model works",
              "Walk left to right through the pipeline. About one minute.")
steps = ["Sensor readings and operating settings",
         "Normalize sensors within each operating regime",
         "Features: current value and 10-cycle trend",
         "Random forest predicts failure risk",
         "Alert when risk stays high for k cycles in a row"]
x = 0.5
for i, label in enumerate(steps):
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.6), Inches(2.15),
                               Inches(2.2))
    shape.fill.solid()
    shape.fill.fore_color.rgb = TEAL if i in (3, 4) else LIGHT
    shape.line.color.rgb = TEAL
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = label
    p.font.size = Pt(17)
    p.font.color.rgb = WHITE if i in (3, 4) else DARK
    p.alignment = PP_ALIGN.CENTER
    if i < len(steps) - 1:
        arrow = s.shapes.add_textbox(Inches(x + 2.15), Inches(3.2), Inches(0.5), Inches(0.6))
        arrow.text_frame.paragraphs[0].text = "\u2192"
        arrow.text_frame.paragraphs[0].font.size = Pt(28)
        arrow.text_frame.paragraphs[0].font.color.rgb = ORANGE
    x += 2.5
bullets(s, [
    "Regimes stop the same sensor reading from meaning different things in different conditions",
    "Only past cycles are used, so the alert could run in real time",
], 0.6, 5.2, 12.0, 1.8, size=20)

# 5. RUL
rul_rows = [["Always-average baseline", "42.0"],
            ["Random forest, single cycle", "18.2"],
            ["Random forest, 10-cycle trend", "18.6"]]
s = new_slide("Step 1: predicting remaining life",
              "The forest is off by about 18 cycles on average; guessing the average is off by 42. "
              "About one minute.")
table(s, ["Model (FD001 held-out)", "Typical error (cycles)"], rul_rows, 0.6, 1.8, 7.2,
      [4.7, 2.5], size=20)
callout(s, "The forest is off by about 18 cycles.\nGuessing the average is off by 42.",
        8.4, 1.8, 4.3, 2.0)
bullets(s, ["Lower error is better", "Used as a check; the warning is the main goal"],
        0.6, 4.6, 12.0, 1.5, size=20)

# 6. Warning
rf, lr = classify[RF], classify[LR]
s = new_slide("Step 2: warning 30 cycles ahead",
              "The random forest keeps false alarms low. Logistic regression catches more but "
              "raises about three times as many false alarms. About one minute.")
table(s, ["Model (FD001 held-out)", "Recall", "Precision", "False alarm cycles", "Median lead (cycles)",
          "Early alerts per engine"],
      [[RF, f2(rf["recall"]), f2(rf["precision"]), rf["false_alarms"],
        f"{float(leads[RF]['lead_median']):.1f}", f2(leads[RF]["early_alerts_per_engine"])],
       [LR, f2(lr["recall"]), f2(lr["precision"]), lr["false_alarms"],
        f"{float(leads[LR]['lead_median']):.1f}", f2(leads[LR]["early_alerts_per_engine"])]],
      0.6, 1.8, 12.1, [3.3, 1.4, 1.5, 2.0, 2.0, 1.9], size=18)
bullets(s, [
    "Random forest is the main model: most failures caught, most warnings correct",
    "All 20 held-out engines were warned before failure by both models",
], 0.6, 4.4, 12.0, 2.0, size=20)

# 7. Transfer
c = splits[(PLAIN_6, "FD002 held-out")]
i2 = splits[(IMPROVED, "FD002 held-out")]
s = new_slide("Step 3: working on a different operating mix",
              "Without regime normalization the FD001 model never warns on FD002. The pooled, tuned "
              "model catches far more. Figures are means over five splits. About one minute.")
picture(s, "fig3_transfer_splits.png", 0.5, 1.6, 7.6, 5.2)
bullets(s, [
    "FD001-only model on FD002, no regime fix: 0 failures caught",
    f"With regime normalization: recall {f2(c['recall_mean'])}, precision {f2(c['precision_mean'])}",
    f"Both datasets, tuned: recall {f2(i2['recall_mean'])}, precision {f2(i2['precision_mean'])}",
], 8.3, 1.9, 4.6, 4.5, size=18)

# 8. Trade-off
cur1 = main[(CURRENT, "FD001 held-out")]
imp1 = main[(IMPROVED, "FD001 held-out")]
s = new_slide("The trade-off: catch more, or raise fewer alarms",
              "The improved model catches more failures on FD001 but raises more false alarms. "
              "This is a plant decision, not a data result. About one minute.")
picture(s, "fig2_tradeoff.png", 0.5, 1.6, 7.7, 4.6)
table(s, ["FD001 held-out", "Current", "Improved"],
      [["Recall", f2(cur1["recall"]), f2(imp1["recall"])],
       ["Precision", f2(cur1["precision"]), f2(imp1["precision"])],
       ["False alarm cycles", cur1["false_alarm_cycles"], imp1["false_alarm_cycles"]]],
      8.5, 1.8, 4.3, [2.3, 1.0, 1.0], size=18)
callout(s, "More failures caught, but more false alarms. The team decides the balance.",
        8.5, 4.4, 4.3, 1.6)

# 9. Robustness
s = new_slide("Are the results stable?",
              "We repeated the whole experiment on five engine splits. The ranking holds on each "
              "split. About one minute.")
rows = []
for version, dataset, label in [
        (CURRENT, "FD001 held-out", "Current (FD001)"),
        (IMPROVED, "FD001 held-out", "Improved (FD001)"),
        (PLAIN_6, "FD002 held-out", "FD001 model, regimes (FD002)"),
        (IMPROVED, "FD002 held-out", "Improved (FD002)")]:
    r = splits[(version, dataset)]
    rows.append([label,
                 f"{f2(r['recall_mean'])} ({f2(r['recall_min'])} to {f2(r['recall_max'])})",
                 f"{f2(r['precision_mean'])} ({f2(r['precision_min'])} to {f2(r['precision_max'])})"])
table(s, ["Version", "Recall mean (range)", "Precision mean (range)"], rows, 0.6, 1.8, 12.1,
      [4.5, 3.8, 3.8], size=20)
bullets(s, ["Five splits, seeds 42, 1, 2, 3 and 4",
            "Improved model catches more failures on FD001 and FD002 in every split"],
        0.6, 5.0, 12.0, 1.8, size=20)

# 10. Conclusions
s = new_slide("Conclusions and limitations",
              "Be clear about the limits: simulated data, a small held-out set, and held-out data "
              "that we looked at during development. About one minute.")
bullets(s, [
    "The current FD001 method works well on its own operating condition",
    "Regime normalization plus training on both datasets makes FD002 usable",
    "The improved model costs more false alarms: a maintenance decision",
    "Limits: simulated data; 20 and 52 held-out engines; held-out data was viewed during development",
    "Next: set the threshold from real inspection and failure costs; test FD003 and FD004",
], 0.6, 1.6, 12.0, 5.2, size=22)

# 11. Questions
s = new_slide("Questions", "Thank the audience and open for questions.")
bullets(s, ["Full report: Maintenance_Report.pdf",
            "Code: scripts in the project folder, with comments"],
        0.6, 2.0, 12.0, 3.0, size=26)

try:
    prs.save(str(OUT))
    print(f"Saved {OUT}")
except PermissionError:
    print(f"Could not write {OUT}: close the file in PowerPoint and run again.")
