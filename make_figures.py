"""Make the four report figures.

1. One engine's sensor trend, with the last 30 cycles (the failure window) shaded.
2. Recall against precision for every alert threshold (improved model, main split).
3. Operating-condition transfer across the five splits (FD002 held-out engines).
4. Warning time per held-out engine, current method against improved model.

Output: maintenance_results/figures/*.png
Run after cmapss_improved.py and cmapss_splits.py, since figures 3 and 4 read their CSVs.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score

from cmapss_improved import THRESHOLDS, fit_and_score, pack
from src.cmapss import require_consecutive, rul_labels
from src.common import DATA_CMAPSS, HORIZON, RESULTS, SEED

FIG = RESULTS / "figures"
TEAL, ORANGE, BLUE, GREY, GOLD = "#16746b", "#c05428", "#477386", "#8a8a8a", "#c49a2a"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG / name}")


def read_rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def fig_engine_example():
    """Sensor 11 for engine 1 over its life, with the failure window shaded."""
    rows = np.loadtxt(DATA_CMAPSS / "train_FD001.txt")
    engine = rows[rows[:, 0] == 1]
    cycles = engine[:, 1]
    sensor = engine[:, 5 + 10]  # column 5 is sensor 1, so column 15 is sensor 11
    rul = rul_labels(engine)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(cycles, sensor, color=TEAL, label="Sensor 11 reading")
    ax.axvspan(cycles.max() - HORIZON, cycles.max(), color=ORANGE, alpha=0.15,
               label=f"Last {HORIZON} cycles (label: fails within {HORIZON})")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Sensor 11 reading")
    ax2 = ax.twinx()
    ax2.plot(cycles, rul, color=GREY, linestyle="--", label="Remaining useful life")
    ax2.set_ylabel("Remaining useful life (cycles)")
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(handles, labels, frameon=False, loc="upper left", fontsize=8)
    ax.set_title("One FD001 engine over its life (training data)")
    save(fig, "fig1_engine_example.png")


def sweep(model, rows, keep, k):
    """Recall and precision for every threshold, with k alerts in a row."""
    X, y, ids, cycles = pack(rows, keep)
    probs = model.predict_proba(X)[:, 1]
    recalls, precisions = [], []
    for thr in THRESHOLDS:
        alert = require_consecutive((probs >= thr).astype(int), ids, cycles, k)
        recalls.append(recall_score(y, alert))
        precisions.append(precision_score(y, alert, zero_division=0))
    return np.array(recalls), np.array(precisions)


def point(model, rows, keep, k, thr):
    """Recall and precision at one setting."""
    X, y, ids, cycles = pack(rows, keep)
    alert = require_consecutive((model.predict_proba(X)[:, 1] >= thr).astype(int), ids, cycles, k)
    return recall_score(y, alert), precision_score(y, alert, zero_division=0)


def fig_tradeoff(artifacts):
    """Recall against precision as the alert threshold moves, for both held-out sets."""
    keep, best = artifacts["keep"], artifacts["best"]
    improved, current = artifacts["improved"], artifacts["current"]
    panels = [
        ("FD001 held-out (20 engines)", artifacts["fd001_held"], current, (1, 0.5)),
        ("FD002 held-out (52 engines)", artifacts["fd002_held"], current, (1, 0.5)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (title, rows, cur_model, cur_setting) in zip(axes, panels):
        for k, color, style in [(1, GREY, "--"), (3, TEAL, "-")]:
            r, p = sweep(improved, rows, keep, k)
            ax.plot(r, p, color=color, linestyle=style, marker="o", markersize=3,
                    label=f"Improved, {k} alert{'s' if k > 1 else ''} in a row")
        # Chosen setting from tuning, and the current method for comparison.
        r, p = point(improved, rows, keep, best["k"], best["threshold"])
        ax.scatter([r], [p], s=110, color=ORANGE, marker="*", zorder=5,
                   label=f"Chosen: {best['k']} in a row, threshold {best['threshold']:.2f}")
        r, p = point(cur_model, rows, keep, cur_setting[0], cur_setting[1])
        ax.scatter([r], [p], s=60, color=BLUE, marker="s", zorder=5,
                   label="Current method (threshold 0.50)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Recall (share of failures caught)")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Precision (share of alerts that were right)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Catching failures against false alarms, by alert threshold", fontsize=11)
    save(fig, "fig2_tradeoff.png")


def fig_transfer(summary):
    """Recall and precision on FD002 held-out engines, mean across splits with min to max."""
    order = [
        ("FD001 only, no regimes", "FD001 only\nno regimes"),
        ("FD001 only, 6 regimes", "FD001 only\n6 regimes"),
        ("Improved (both datasets, tuned)", "Both datasets\ntuned"),
    ]
    rows = {r["version"]: r for r in summary if r["dataset"] == "FD002 held-out"}
    labels = [short for _, short in order]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, metric, color in [(axes[0], "recall", TEAL), (axes[1], "precision", ORANGE)]:
        means = [float(rows[v][f"{metric}_mean"]) for v, _ in order]
        lo = [float(rows[v][f"{metric}_mean"]) - float(rows[v][f"{metric}_min"]) for v, _ in order]
        hi = [float(rows[v][f"{metric}_max"]) - float(rows[v][f"{metric}_mean"]) for v, _ in order]
        x = np.arange(len(order))
        ax.bar(x, means, 0.55, color=color, alpha=0.8)
        ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="black", capsize=4)
        for i, m in enumerate(means):
            ax.text(i, m + 0.04, f"{m:.2f}", ha="center", fontsize=9)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_title(metric.capitalize(), fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("FD002 held-out engines across five splits (bar: mean, whisker: min to max)",
                 fontsize=10)
    save(fig, "fig3_transfer_splits.png")


def fig_lead_time():
    """Warning time per held-out engine, for the main split."""
    engines = read_rows("improved_engine_leads.csv")
    groups = [
        ("FD001 held-out", "Current (FD001 only, threshold 0.5)", "Current\nFD001"),
        ("FD001 held-out", "Improved (both datasets, tuned)", "Improved\nFD001"),
        ("FD002 held-out", "FD001 only, 6 regimes", "FD001 only\nFD002"),
        ("FD002 held-out", "Improved (both datasets, tuned)", "Improved\nFD002"),
    ]
    colors = [BLUE, TEAL, BLUE, TEAL]
    data, labels = [], []
    for (dataset, version, short), _ in zip(groups, colors):
        rows = [r for r in engines if r["dataset"] == dataset and r["version"] == version]
        leads = [float(r["lead"]) for r in rows if r["warned"] == "True" and r["has_window"] == "True"]
        missed = sum(1 for r in rows if r["warned"] == "False" and r["has_window"] == "True")
        data.append(leads)
        labels.append(f"{short}\n({missed} of {len(rows)} missed)")

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.axhline(HORIZON, color=ORANGE, linestyle="--", linewidth=1, label=f"{HORIZON}-cycle mark")
    ax.set_ylabel("Warning time at first alert (cycles before failure)")
    ax.set_title("Warning time per held-out engine (main split)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig4_lead_time.png")


def main():
    fig_engine_example()
    _, _, artifacts = fit_and_score(SEED)
    fig_tradeoff(artifacts)
    fig_transfer(read_rows("split_summary.csv"))
    fig_lead_time()


if __name__ == "__main__":
    main()
