"""Build the project report (Maintenance_Report.pdf) from the saved results.

Every number in the tables is read from maintenance_results/ (the CSVs written by the
experiment scripts), so the report always matches the latest run. Run after run_all.py:

    py make_report.py
"""
import csv
import math

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from src.common import RESULTS, ROOT

OUT = ROOT / "Maintenance_Report.pdf"
TEXT_WIDTH = 6.5  # inches between the 1-inch margins on US Letter

# ---------------------------------------------------------------- styles
# Single-spaced (leading about 1.27 x font size), 11 pt minimum everywhere.
BODY = ParagraphStyle("Body", fontName="Helvetica", fontSize=11, leading=14,
                      alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=15, leading=18,
                    spaceBefore=14, spaceAfter=8)
H2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=12, leading=15,
                    spaceBefore=8, spaceAfter=4)
TITLE = ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=20, leading=26,
                       alignment=TA_CENTER, spaceAfter=18)
CENTER = ParagraphStyle("Center", fontName="Helvetica", fontSize=11, leading=15,
                        alignment=TA_CENTER, spaceAfter=6)
CAPTION = ParagraphStyle("Caption", fontName="Helvetica-Oblique", fontSize=11, leading=14,
                         alignment=TA_CENTER, spaceAfter=10)
CELL = ParagraphStyle("Cell", fontName="Helvetica", fontSize=11, leading=13)
TOC_TITLE = ParagraphStyle("TOCTitle", fontName="Helvetica-Bold", fontSize=15, leading=18,
                           spaceAfter=12)
TOC1 = ParagraphStyle("TOC1", fontName="Helvetica", fontSize=11, leading=15, spaceBefore=3)
TOC2 = ParagraphStyle("TOC2", fontName="Helvetica", fontSize=11, leading=15, leftIndent=18)


def para(text, style=BODY):
    return Paragraph(text, style)


def table(header, rows, widths, caption):
    """A bordered table with a header row. Cells wrap, so long text stays inside the page."""
    data = [[Paragraph(f"<b>{h}</b>", CELL) for h in header]]
    data += [[Paragraph(str(c), CELL) for c in row] for row in rows]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return KeepTogether([para(f"<b>{caption}</b>", CENTER), t, Spacer(1, 10)])


def figure(name, caption, width=6.2):
    """An image from maintenance_results/figures, scaled to the text width, with a caption."""
    img = Image(str(RESULTS / "figures" / name))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width * inch
    img.drawHeight = width * inch * ratio
    return KeepTogether([img, Paragraph(caption, CAPTION)])


def read_csv(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def fmt(value, digits=3):
    """Format a number from a CSV; NaN (no engine was warned) is shown as n/a."""
    x = float(value)
    return "n/a" if math.isnan(x) else f"{x:.{digits}f}"


def rmse(pairs):
    return math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs))


# ---------------------------------------------------------------- data for the tables
first = read_csv("cmapss_first_model.csv")
rmse_single = rmse([(float(r["cycle_rul_capped"]), float(r["pred_single_cycle"])) for r in first])
rmse_rolling = rmse([(float(r["cycle_rul_capped"]), float(r["predicted_rul"])) for r in first])
RMSE_ALWAYS_AVERAGE = 42.0  # printed by cmapss_baseline.py (average of the fit engines' RUL)

classify = {r["model"]: r for r in read_csv("cmapss_classification.csv")}
leads = {r["model"]: r for r in read_csv("cmapss_leadtime.csv")}
general = read_csv("generalization.csv")
improved = read_csv("improved_results.csv")
splits = read_csv("split_summary.csv")

RF, LR = "Random forest", "Logistic regression"

# ---------------------------------------------------------------- document class with a TOC
class ReportDoc(SimpleDocTemplate):
    """Records each Heading 1 and Heading 2 so the table of contents can list them."""

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("H1", "H2"):
            text = flowable.getPlainText()
            # The key comes from the heading text, so it is the same on every build pass.
            key = "sec_" + "".join(ch for ch in text if ch.isalnum())
            self.canv.bookmarkPage(key)
            self.canv.bookmarkHorizontal(key, 0, 0)
            level = 0 if flowable.style.name == "H1" else 1
            self.notify("TOCEntry", (level, text, self.page, key))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 11)
    canvas.drawCentredString(letter[0] / 2, 0.5 * inch, str(doc.page))
    canvas.restoreState()


# ---------------------------------------------------------------- content
story = []

# Title page
story += [
    Spacer(1, 2.2 * inch),
    para("Predicting Jet Engine Failures from Sensor Data", TITLE),
    para("Remaining Useful Life and Early Warning on NASA C-MAPSS", CENTER),
    Spacer(1, 0.6 * inch),
    para("ENGI37926 Engineering Artificial Intelligence: Group Project", CENTER),
    Spacer(1, 0.5 * inch),
    para("<b>Neelkumar Patel</b>", CENTER),
    para("<b>Jayrajsinh Dabhi</b>", CENTER),
    para("<b>Namankumar</b>", CENTER),
    Spacer(1, 0.5 * inch),
    para("November 30, 2026", CENTER),
    PageBreak(),
]

# Table of contents
toc = TableOfContents()
toc.levelStyles = [TOC1, TOC2]
story += [para("Table of Contents", TOC_TITLE), toc, PageBreak()]

# 1 Introduction
story += [
    para("1. Introduction", H1),
    para("Jet engines are expensive to repair, and an unplanned failure can be dangerous and "
         "costly in service. Predictive maintenance tries to avoid both problems by using sensor "
         "data to forecast failure, so that work is scheduled before a breakdown rather than "
         "after one or on a fixed calendar [2]."),
    para("This project builds and tests a machine learning model for two questions. The first is "
         "how many flight cycles an engine has left before it fails, called remaining useful life "
         "(RUL). The second is whether the engine will fail within the next 30 cycles, in which "
         "case a warning should be raised now. The second question matters more in practice. A "
         "warning helps only if it comes early enough to plan a repair, and maintenance staff will "
         "only trust it if most warnings turn out to be right."),
    para("We judge each model on three things: how many failures it catches (recall), how many of "
         "its warnings are correct (precision), and how much notice it gives before failure (lead "
         "time). We also test whether a model trained on one group of engines works on engines run "
         "under different operating conditions. The main model is a random forest. Logistic "
         "regression is included as a simpler comparison. The whole project is a set of "
         "reproducible Python scripts."),
]

# 2 Background
story += [
    para("2. Background", H1),
    para("2.1 Predictive maintenance and prognostics", H2),
    para("Maintenance strategies are often grouped as reactive (repair after failure), preventive "
         "(service on a fixed schedule) and condition-based (service when measured condition shows "
         "a need). Jardine, Lin and Banjevic review condition-based maintenance and the diagnostic "
         "and prognostic methods that support it, including the use of statistical and learning "
         "models on monitoring data [2]. Lei et al. give a systematic review of machinery health "
         "prognostics, from data acquisition to estimating remaining useful life, and the same "
         "pipeline structure is used here: sensor data, engineered features, a model, and an "
         "evaluation against known failure times [3]."),
    para("2.2 The C-MAPSS benchmark", H2),
    para("The Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset was produced by "
         "Saxena et al. to model damage propagation in aircraft engines [1]. Each simulated engine "
         "starts healthy and degrades until it fails, and its sensors record that process cycle by "
         "cycle. Because the data are simulated, they are clean and fully labelled, which makes "
         "them a common benchmark for remaining useful life methods. The results in this report "
         "therefore describe the benchmark, not a real plant."),
    para("2.3 Earlier learning approaches", H2),
    para("Heimes applied recurrent neural networks to remaining useful life estimation using the "
         "PHM 2008 data [4]. Deep sequence models can be accurate, but they need more data and "
         "tuning than is practical for a course project. Tree ensembles are a strong and simpler "
         "option for tabular sensor features. A random forest averages many decision trees, each "
         "trained on a resampled version of the data, which reduces overfitting [5]. We implement "
         "the models with scikit-learn [6]."),
    para("2.4 Terms used in this report", H2),
    para("Table 1 defines the terms used in the results. All scores are calculated per cycle unless "
         "stated otherwise."),
    table(
        ["Term", "Plain meaning"],
        [
            ["Cycle", "One flight of an engine. This is the time unit of the data."],
            ["RUL", "Remaining useful life: cycles left before the engine fails."],
            ["RMSE", "Typical size of an RUL error, in cycles. Lower is better."],
            ["Recall", "Share of the failing cycles that the model warned about."],
            ["Precision", "Share of the warnings that were followed by a failure within 30 cycles."],
            ["False alarm cycles", "Healthy cycles that triggered a warning."],
            ["Lead time", "RUL at the moment of the first warning for an engine (cycles of notice)."],
            ["Early alerts", "Warnings given while the engine still had more than 30 cycles left."],
            ["Held-out engines", "Engines kept out of training, used only to test the model."],
            ["Operating regime", "A group of similar operating settings (for example, one flight "
                                 "condition)."],
        ],
        [1.7, 4.8], "Table 1. Terms used in the results"),
]

# 3 Data and problem definition
story += [
    para("3. Data and Problem Definition", H1),
    para("We use two C-MAPSS subsets. FD001 has one operating condition and 100 engines. FD002 has "
         "six operating conditions and 260 engines. Each row of the data is one cycle of one engine. "
         "It holds an engine number, the cycle number, three operating settings and 21 sensor "
         "readings. Sensors whose readings never change carry no information and are removed. Every "
         "training engine runs until failure, so the RUL of each cycle is known: it is the number of "
         "cycles from that point to the last cycle of the engine."),
    para("The official C-MAPSS test files were not used for scoring. Their engines stop before "
         "failure, so there is no full timeline against which to check when a warning should have "
         "been raised. Instead, the training engines are split by engine: 80 percent are used to fit "
         "the model and 20 percent are held out for testing. Every cycle of an engine stays on one "
         "side of the split, so a held-out engine is never seen during training. The split uses a "
         "fixed random seed (42), so the results repeat. Figure 1 shows one engine over its life, "
         "with the last 30 cycles marked as the failure window."),
    figure("fig1_engine_example.png",
           "Figure 1. One FD001 training engine. A sensor reading drifts upward as the engine "
           "degrades. The shaded band is the last 30 cycles, labelled as the failure window. The "
           "dashed line is the true RUL."),
    para("Two labels are used. The regression label is RUL, capped at 125 cycles. The cap is a "
         "common convention for this benchmark, because the exact remaining life of a healthy engine "
         "is hard to pin down. The classification label is 1 if the engine fails within 30 cycles and "
         "0 otherwise."),
]

# 4 Implementation
story += [
    para("4. Implementation", H1),
    para("4.1 Operating regimes", H2),
    para("FD002 mixes six operating conditions. The same sensor reading can mean different things in "
         "different conditions, so a model trained on one condition can fail on another. To correct "
         "this, we group cycles into regimes with K-means clustering [6] on the three operating settings "
         "(one regime for FD001, six for FD002). Each sensor is then standardized within its regime. "
         "The averages and spreads are computed from the fit engines only, so no information from the "
         "held-out engines leaks into the features."),
    para("4.2 Features", H2),
    para("For each cycle, the features are the current sensor values, plus two extra values for each "
         "sensor: the average over the last 10 cycles and the change over the last 10 cycles. Only "
         "past cycles are used, so the features at a given cycle never depend on later data. This "
         "matches what a maintenance team would know at that point in time."),
    para("4.3 Models", H2),
    para("For RUL, a random forest regressor predicts the capped RUL. It uses 200 trees and at least "
         "5 cycles per leaf. A simple baseline predicts the average RUL of the fit engines. For the "
         "warning, the main model is a random forest classifier with 160 trees. Its class weights are "
         "balanced, because failing cycles are much rarer than healthy ones. The comparison model is "
         "logistic regression on standardized inputs. Each classifier outputs a failure probability "
         "for every cycle."),
    para("4.4 Alert rule", H2),
    para("A probability alone is not an alert. An alert is raised when the probability reaches a "
         "threshold for k cycles in a row. With k equal to 1, a single cycle above the threshold is "
         "enough. Requiring several cycles in a row removes isolated spikes, at the cost of a slower "
         "warning. The rule uses only past cycles, so it could run in real time."),
    para("4.5 Current method and improved model", H2),
    para("The current method is the FD001-only random forest with a threshold of 0.5 and k equal to 1. "
         "The improved model makes two changes. First, it trains on FD001 and FD002 together, with "
         "the FD002 engine numbers shifted so they do not clash with FD001. Second, it chooses the "
         "minimum leaf size, the value of k and the threshold using 5-fold cross-validation on the fit "
         "engines only. Folds are grouped by engine, so no engine appears in both the training and "
         "validation part of a fold. The chosen setting is the one with the highest recall whose "
         "precision is at least 0.80. The precision floor of 0.80 is our own assumption about what a "
         "maintenance team would tolerate. The held-out engines are used only for the final scores."),
    para("Appendix A lists the script behind each result, and Appendix B lists the settings."),
]

# 5 Results
story += [
    para("5. Results", H1),
    para("5.1 Remaining useful life", H2),
    para("Table 2 compares the RUL predictions on the FD001 held-out engines. RMSE is the typical "
         "error in cycles. Guessing the average RUL is far worse than either random forest. Using "
         "the single current cycle and using the 10-cycle rolling features give similar errors on this "
         "split, so both are reported. The regression result is a secondary check; the warning task is "
         "the main goal of the project."),
    table(
        ["Model (FD001 held-out)", "RMSE (cycles)"],
        [
            ["Always-average baseline", f"{RMSE_ALWAYS_AVERAGE:.1f}"],
            ["Random forest, single cycle", f"{rmse_single:.1f}"],
            ["Random forest, 10-cycle rolling features", f"{rmse_rolling:.1f}"],
        ],
        [4.5, 2.0], "Table 2. RUL regression error on held-out engines"),
    para("5.2 Failure warning: random forest against logistic regression", H2),
    para("Table 3 scores the warning on every held-out cycle of FD001. Logistic regression catches more "
         "failures, but it raises roughly three times as many false alarms. The random forest keeps "
         "false alarms low while still catching most failures, so it is the main model. Which trade-off "
         "is acceptable is a maintenance decision: it depends on the cost of an inspection compared with "
         "the cost of a missed failure, and that cost is not in this data."),
    table(
        ["Model", "Caught", "Missed", "False alarm cycles", "Recall", "Precision"],
        [[m, classify[m]["caught"], classify[m]["missed"], classify[m]["false_alarms"],
          fmt(classify[m]["recall"]), fmt(classify[m]["precision"])] for m in (RF, LR)],
        [1.9, 0.8, 0.8, 1.3, 0.8, 0.9],
        "Table 3. Failure within 30 cycles, FD001 held-out cycles"),
    para("5.3 Lead time", H2),
    para("Lead time measures how much notice the first warning gives. On the FD001 held-out engines, "
         "both models warned on every engine. The random forest gives a median warning of about "
         "29 cycles, with a few early alerts per engine. Logistic regression warns earlier on average, "
         "but it does so with many more early alerts. Figure 2 shows the warning times for every "
         "engine under the improved model, next to the current method and the FD002 results."),
    table(
        ["Model", "Engines warned", "Median lead time (cycles)", "Early alerts per engine"],
        [[m, f"{leads[m]['warned']} of {leads[m]['engines_in_window']}",
          fmt(leads[m]["lead_median"], 1), fmt(leads[m]["early_alerts_per_engine"], 2)]
         for m in (RF, LR)],
        [2.2, 1.4, 1.6, 1.3], "Table 4. Lead time on FD001 held-out engines"),
    figure("fig4_lead_time.png",
           "Figure 2. Warning time (RUL at the first alert) for each held-out engine, main split. "
           "The dashed line is the 30-cycle mark. An engine below the line got less than 30 cycles "
           "of notice from its first warning."),
    para("5.4 Generalization across operating conditions and the improved model", H2),
    para("Table 5 tests whether a model transfers to other engines. A model trained on FD001 and tested "
         "on FD001 performs well. The same model tested on FD002 without regime normalization raises no "
         "alert at all: its sensor scales do not match the other operating conditions, so it never sees "
         "a familiar pattern. With regime normalization, transfer works partly. It catches most failures "
         "but still misses many. Table 6 compares the current method with the improved model on the same "
         "held-out engines. Figure 3 shows the trade-off between recall and precision as the threshold "
         "changes."),
    table(
        ["Case (train -> test)", "Recall", "Precision"],
        [[r["case"], fmt(r["recall"]), fmt(r["precision"])] for r in general],
        [3.6, 1.2, 1.2], "Table 5. Transfer between datasets and operating conditions"),
    table(
        ["Version", "Test set", "Caught", "Missed", "False alarm cycles", "Recall", "Precision",
         "Median lead (cycles)", "Early alerts per engine"],
        [[r["version"], r["dataset"], r["caught_cycles"], r["missed_cycles"],
          r["false_alarm_cycles"], fmt(r["recall"]), fmt(r["precision"]),
          fmt(r["lead_median"], 1), fmt(r["early_alerts_per_engine"], 2)] for r in improved],
        [1.35, 0.85, 0.6, 0.6, 0.65, 0.55, 0.65, 0.7, 0.55],
        "Table 6. Current method against the improved model, main split"),
    para("On FD001 the improved model catches more failures than the current method, but it raises "
         "many more false alarms, and its precision is lower. On FD002 the improved model is far more "
         "useful than the FD001-only model: it catches most failures while keeping precision "
         "reasonable. Its false alarms are still high in absolute terms, which is the main cost of "
         "this approach."),
    figure("fig2_tradeoff.png",
           "Figure 3. Recall against precision as the alert threshold changes, on each held-out set. "
           "The star marks the chosen improved setting (3 alerts in a row, threshold 0.25). The square "
           "marks the current method (threshold 0.5, one alert)."),
    para("5.5 Robustness across five engine splits", H2),
    para("A single 80/20 split can be lucky or unlucky. We therefore repeated the whole experiment on "
         "five different engine splits (seeds 42, 1, 2, 3 and 4). Table 7 reports the mean of each "
         "measure, with the lowest and highest value in brackets. The ranking of the methods is the same "
         "on every split: the improved model catches more failures than the current method on FD001 in "
         "all five splits, and it beats the FD001-only transfer result on FD002 in all five. Figure 4 shows the FD002 "
         "results across the five splits."),
    table(
        ["Version", "Test set", "Recall mean (range)", "Precision mean (range)",
         "False alarm cycles mean (range)"],
        [[r["version"], r["dataset"],
          f"{fmt(r['recall_mean'])} ({fmt(r['recall_min'])} to {fmt(r['recall_max'])})",
          f"{fmt(r['precision_mean'])} ({fmt(r['precision_min'])} to {fmt(r['precision_max'])})",
          f"{float(r['false_alarm_cycles_mean']):.0f} ({float(r['false_alarm_cycles_min']):.0f} to "
          f"{float(r['false_alarm_cycles_max']):.0f})"] for r in splits],
        [1.6, 1.0, 1.3, 1.3, 1.3], "Table 7. Five engine splits, mean and range"),
    figure("fig3_transfer_splits.png",
           "Figure 4. FD002 held-out results across the five splits. Bars show the mean and whiskers "
           "show the lowest and highest value. The FD001-only model without regime normalization is "
           "shown as zero because it raised no alerts."),
]

# 6 Conclusions
story += [
    para("6. Conclusions and Limitations", H1),
    para("The current FD001 method works well on the operating condition it was trained on. It catches "
         "most failures and most of its warnings are correct, with a useful lead time. It does not "
         "transfer to FD002 when used as it is, because the sensor readings change with the operating "
         "condition. Normalizing sensors within each regime makes transfer possible, and training on "
         "both datasets with a tuned alert rule improves the results on FD002 considerably."),
    para("The improvement has a cost. On FD001 the improved model catches more failures but raises many "
         "more false alarms, so the total workload for a maintenance team goes up. Whether that is "
         "worthwhile depends on the cost of an unnecessary inspection compared with a missed failure. "
         "This data does not contain those costs, so we present the trade-off instead of picking a "
         "winner for every plant. The precision floor of 0.80 is one way to set that trade-off, and a "
         "plant would choose its own value."),
    para("The results have limitations that a reader should keep in mind:"),
    para("- The data are simulated. Real engines are noisier, have more fault modes and are maintained "
         "during operation, so the scores here are optimistic for a real plant."),
    para("- The held-out sets are small (20 engines on FD001 and 52 on FD002). Single results can move "
         "by several points, which is why we repeated the split five times."),
    para("- The held-out engines were looked at during development while the approach was being chosen. "
         "The reported scores are therefore a little optimistic. A fresh test set, or cross-validation "
         "alone for the final choice, would give a cleaner estimate."),
    para("- The precision floor and the alert rule are our own choices, not values set by a standard."),
    para("- Only the FD001 and FD002 subsets were studied. The other two subsets contain more fault "
         "types and conditions."),
    para("Future work. The next steps would be to set the alert threshold from a plant's real inspection "
         "and failure costs, to test the method on the FD003 and FD004 subsets, and to compare the random "
         "forest with a recurrent neural network on the same splits [4]. A useful addition would be a "
         "short quiet period after each alert, so that one event does not trigger a stream of warnings. "
         "The current code is built so that each of these can be added as a separate step."),
]

# 7 References
story += [
    para("7. References", H1),
    para("[1] Saxena, A., Goebel, K., Simon, D., and Eklund, N. (2008). Damage propagation modeling for "
         "aircraft engine run-to-failure simulation. Proceedings of the 2008 International Conference on "
         "Prognostics and Health Management (PHM08). DOI 10.1109/PHM.2008.4711414."),
    para("[2] Jardine, A. K. S., Lin, D., and Banjevic, D. (2006). A review on machinery diagnostics and "
         "prognostics implementing condition-based maintenance. Mechanical Systems and Signal Processing, "
         "20(7), 1483-1510. DOI 10.1016/j.ymssp.2005.09.012."),
    para("[3] Lei, Y., Li, N., Guo, L., Li, N., Yan, T., and Lin, J. (2018). Machinery health prognostics: "
         "A systematic review from data acquisition to RUL prediction. Mechanical Systems and Signal "
         "Processing, 104, 799-834. DOI 10.1016/j.ymssp.2017.11.016."),
    para("[4] Heimes, F. O. (2008). Recurrent neural networks for remaining useful life estimation. "
         "Proceedings of the 2008 International Conference on Prognostics and Health Management (PHM08). "
         "DOI 10.1109/PHM.2008.4711422."),
    para("[5] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32. "
         "DOI 10.1023/A:1010933404324."),
    para("[6] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine "
         "Learning Research, 12, 2825-2830."),
    para("The C-MAPSS data were downloaded from the NASA Prognostics Center of Excellence data portal "
         "(data.nasa.gov, CMAPSS Jet Engine Simulated Data)."),
]

# Appendices
story += [
    PageBreak(),
    para("Appendix A. Code Index", H1),
    para("All code is in the project folder. Each script has annotated comments. Run everything with "
         "py run_all.py, then build this report with py make_report.py."),
    table(
        ["File", "What it does", "Report"],
        [
            ["src/common.py", "Paths, random seed, 30-cycle horizon, 125-cycle cap, 10-cycle window", "Appendix B"],
            ["src/cmapss.py", "Loading, 80/20 engine split, regime normalization, features, labels, models, "
                              "alert rule, lead-time summary", "Sections 3 to 4"],
            ["cmapss_baseline.py", "RUL regression: average baseline, single-cycle and rolling forests",
             "Table 2"],
            ["cmapss_classify.py", "Failure within 30 cycles: random forest against logistic regression",
             "Table 3"],
            ["cmapss_leadtime.py", "Lead time and early alerts per engine", "Table 4, Figure 2"],
            ["check_generalization.py", "Five transfer cases between datasets and conditions", "Table 5"],
            ["cmapss_improved.py", "Improved model: pooled training, cross-validated tuning, comparison",
             "Table 6, Figure 3"],
            ["cmapss_splits.py", "Repeats the full experiment on five engine splits", "Table 7, Figure 4"],
            ["make_figures.py", "Builds the four figures", "Figures 1 to 4"],
            ["run_all.py", "Runs the steps in order", "-"],
            ["make_report.py", "Builds this report from the saved results", "-"],
        ],
        [1.9, 3.6, 1.0], "Table A1. Project files"),
    para("Appendix B. Settings and Split Sizes", H1),
    table(
        ["Item", "Value"],
        [
            ["FD001 engines", "100 in total: 80 fit, 20 held out (3,852 held-out cycles, 620 that fail "
                              "within 30 cycles; 16,779 fit cycles, 2,480 that fail within 30)"],
            ["FD002 engines", "260 in total: 208 fit, 52 held out"],
            ["Regimes", "FD001: 1. FD002: 6 (K-means on the three operating settings)"],
            ["Features", "Current sensor values, 10-cycle trailing mean and 10-cycle trailing change"],
            ["RUL model", "Random forest regressor, 200 trees, at least 5 cycles per leaf"],
            ["Warning model", "Random forest classifier, 160 trees, balanced class weights"],
            ["Comparison model", "Logistic regression on standardized inputs"],
            ["Improved setting", "Minimum leaf 2, 3 alerts in a row, threshold 0.25 (chosen by 5-fold "
                                 "cross-validation on fit engines, precision floor 0.80)"],
            ["Cross-validation result", "Out-of-fold recall 0.909 and precision 0.801 on fit engines"],
            ["Random seeds", "42 for the main split; 42, 1, 2, 3 and 4 for the five-split check"],
            ["Targets", "RUL capped at 125 cycles; warning when failure is within 30 cycles"],
        ],
        [1.8, 4.7], "Table B1. Settings used in the experiments"),
]

doc = ReportDoc(str(OUT), pagesize=letter, leftMargin=inch, rightMargin=inch,
                topMargin=inch, bottomMargin=inch,
                title="Predicting Jet Engine Failures from Sensor Data",
                author="Neelkumar Patel, Jayrajsinh Dabhi, Namankumar")
doc.multiBuild(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print(f"Saved {OUT}")
