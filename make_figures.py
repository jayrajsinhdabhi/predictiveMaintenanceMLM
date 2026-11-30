"""Make the report figures from the saved results.

Output: maintenance_results/figures/*.png
Run after the classification and lead-time steps, since it reads the CSVs they write.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import HORIZON, RESULTS, WINDOW

FIG = RESULTS / "figures"
TEAL, ORANGE, BLUE = "#16746b", "#c05428", "#477386"
MODEL_COLORS = {"Logistic regression": BLUE, "Random forest": TEAL}


def read_rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG / name}")


def fig_classification():
    """Recall and precision for fail-within-30-cycles, random forest vs logistic regression."""
    rows = read_rows("cmapss_classification.csv")
    names = [r["model"] for r in rows]
    recall = [float(r["recall"]) for r in rows]
    precision = [float(r["precision"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(names))
    ax.bar(x - 0.2, recall, 0.4, color=TEAL, label="Recall (failures caught)")
    ax.bar(x + 0.2, precision, 0.4, color=ORANGE, label="Precision (alerts that were right)")
    for i, (r, p) in enumerate(zip(recall, precision)):
        ax.text(i - 0.2, r + 0.02, f"{r:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, p + 0.02, f"{p:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"C-MAPSS: fail within {HORIZON} cycles ({WINDOW}-cycle rolling features)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "fig_cmapss_classification.png")


def fig_lead_time():
    """Lead time at the first alert, for engines near failure."""
    engines = read_rows("cmapss_engine_leads.csv")
    summary = read_rows("cmapss_leadtime.csv")

    data, labels = [], []
    for s in summary:
        name = s["model"]
        leads = [float(r["lead"]) for r in engines
                 if r["model"] == name and r["has_window"] == "True" and r["warned"] == "True"]
        data.append(leads)
        labels.append(f"{name}\n({s['missed']} of {s['engines_in_window']} missed)")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5)
    for patch, s in zip(bp["boxes"], summary):
        patch.set_facecolor(MODEL_COLORS[s["model"]])
        patch.set_alpha(0.65)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=9)
    ax.axhline(HORIZON, color=ORANGE, linestyle="--", linewidth=1, label=f"{HORIZON}-cycle window")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylabel("Lead time (cycles before failure)")
    ax.set_title("Warning time at the first alert (engines near failure)")
    save(fig, "fig_lead_time.png")


def fig_early_alerts():
    """False-alarm cost: early alerts per engine across all test engines."""
    summary = read_rows("cmapss_leadtime.csv")
    names = [s["model"] for s in summary]
    vals = [float(s["early_alerts_per_engine"]) for s in summary]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, vals, color=[MODEL_COLORS[n] for n in names], width=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel(f"Early alerts per engine (more than {HORIZON} cycles early)")
    ax.set_title("False-alarm cost (100 test engines)")
    save(fig, "fig_early_alerts.png")


def main():
    fig_classification()
    fig_lead_time()
    fig_early_alerts()


if __name__ == "__main__":
    main()
