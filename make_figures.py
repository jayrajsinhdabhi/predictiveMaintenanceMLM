"""Make the report figures from the saved results.

Output: maintenance_results/figures/*.png
Run after run_all.py, since it reads the CSVs that script writes.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.cmapss import (feature_names, load_cmapss, make_models, out_of_fold_alerts,
                        per_engine, rolling_features, test_rul_every_cycle,
                        train_rul, varying_features)
from src.common import HORIZON, RESULTS, WINDOW

FIG = RESULTS / "figures"
TEAL, ORANGE, GREY, BLUE, GOLD = "#16746b", "#c05428", "#8a8a8a", "#477386", "#c49a2a"
MODEL_COLORS = {
    "Single-sensor rule": GOLD,
    "Logistic regression": BLUE,
    "Decision tree": GREY,
    "Random forest": TEAL,
}


def read_rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG / name}")


def fig_cmapss_rul_scatter():
    """Predicted vs true remaining life for the 100 test engines (10-cycle rolling RF)."""
    rows = read_rows("cmapss_first_model.csv")
    true = np.array([float(r["true_rul_capped"]) for r in rows])
    pred = np.array([float(r["predicted_rul"]) for r in rows])
    err = np.sqrt(np.mean((pred - true) ** 2))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(true, pred, color=TEAL, s=24, alpha=0.8)
    ax.plot([0, 125], [0, 125], color=GREY, linestyle="--", label="Perfect prediction")
    ax.set_xlabel("True remaining life (cycles, capped at 125)")
    ax.set_ylabel("Predicted remaining life (cycles)")
    ax.set_title(f"C-MAPSS test engines: {WINDOW}-cycle rolling RF (RMSE {err:.1f})")
    ax.legend(frameon=False)
    save(fig, "fig_cmapss_rul_scatter.png")


def fig_cmapss_classification():
    """Recall and precision for fail-within-30-cycles, single-sensor rule vs ML models."""
    rows = read_rows("cmapss_classification.csv")
    names = [r["model"] for r in rows]
    recall = [float(r["recall"]) for r in rows]
    precision = [float(r["precision"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    ax.bar(x - 0.2, recall, 0.4, color=TEAL, label="Recall (failures caught)")
    ax.bar(x + 0.2, precision, 0.4, color=ORANGE, label="Precision (alerts that were right)")
    for i, (r, p) in enumerate(zip(recall, precision)):
        ax.text(i - 0.2, r + 0.02, f"{r:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, p + 0.02, f"{p:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"C-MAPSS: fail within {HORIZON} cycles (single-sensor rule vs {WINDOW}-cycle rolling ML)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "fig_cmapss_classification.png")


def lead_times():
    """Lead time (RUL at first alert) for in-window engines, for both evaluations."""
    train, test, rul_key = load_cmapss()
    rul_train = train_rul(train)
    y_train = (rul_train <= HORIZON).astype(int)
    keep = varying_features(train)
    col_names = feature_names(keep)
    n_raw = len(col_names)
    X_train = rolling_features(train, keep, window=WINDOW)
    groups = train[:, 0]
    rul_test = test_rul_every_cycle(test, rul_key)
    X_test = rolling_features(test, keep, window=WINDOW)

    leads = {}
    for name in make_models(n_raw_features=n_raw, col_names=col_names):
        alert_cv = out_of_fold_alerts(X_train, y_train, groups, name,
                                      n_raw_features=n_raw, col_names=col_names)
        cv = [r for r in per_engine(train[:, 0], rul_train, alert_cv) if r["has_window"]]
        model = make_models(n_raw_features=n_raw, col_names=col_names)[name]
        model.fit(X_train, y_train)
        te = [r for r in per_engine(test[:, 0], rul_test, model.predict(X_test)) if r["has_window"]]
        leads[name] = {
            "Training CV": [r["lead"] for r in cv if r["warned"]],
            "Official test": [r["lead"] for r in te if r["warned"]],
            "missed": {
                "Training CV": (sum(not r["warned"] for r in cv), len(cv)),
                "Official test": (sum(not r["warned"] for r in te), len(te)),
            },
        }
    return leads


def fig_lead_time(leads):
    """Distribution of lead time per model, for in-window engines only."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    short = {
        "Single-sensor rule": "Single-sensor\nrule",
        "Logistic regression": "Logistic\nregression",
        "Decision tree": "Decision\ntree",
        "Random forest": "Random\nforest",
    }
    for ax, evaluation in zip(axes, ["Training CV", "Official test"]):
        names = list(leads)
        data = [leads[n][evaluation] for n in names]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5)
        for patch, n in zip(bp["boxes"], names):
            patch.set_facecolor(MODEL_COLORS[n])
            patch.set_alpha(0.65)
        labels = []
        for n in names:
            missed, total = leads[n]["missed"][evaluation]
            labels.append(f"{short[n]}\n({missed}/{total} missed)")
        ax.set_xticks(range(1, len(names) + 1), labels, fontsize=8)
        ax.axhline(HORIZON, color=ORANGE, linestyle="--", linewidth=1,
                   label=f"{HORIZON}-cycle window")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        _, total = leads[names[0]]["missed"][evaluation]
        ax.set_title(f"{evaluation} ({total} in-window engines)")
        ax.set_ylabel("Lead time (cycles before failure)")
    fig.suptitle("Warning time at the first alert (in-window engines only)")
    save(fig, "fig_lead_time.png")


def fig_early_alerts():
    """False-alarm cost: early alerts per engine across all 100 engines."""
    rows = read_rows("cmapss_leadtime.csv")
    cv = [r for r in rows if r["evaluation"] == "Training CV"]
    te = [r for r in rows if r["evaluation"] == "Official test"]
    names = [r["model"] for r in cv]
    cv_vals = [float(r["early_alerts_per_engine"]) for r in cv]
    te_vals = [float(r["early_alerts_per_engine"]) for r in te]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    ax.bar(x - 0.2, cv_vals, 0.4, color=BLUE, label="Training CV (100 engines)")
    ax.bar(x + 0.2, te_vals, 0.4, color=TEAL, label="Official test (100 engines)")
    for i, (a, b) in enumerate(zip(cv_vals, te_vals)):
        ax.text(i - 0.2, a + 0.2, f"{a:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.2, b + 0.2, f"{b:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel(f"Early alerts per engine (more than {HORIZON} cycles early)")
    ax.set_title("False-alarm cost by model (all 100 engines)")
    ax.legend(frameon=False)
    save(fig, "fig_early_alerts.png")


def main():
    fig_cmapss_rul_scatter()
    fig_cmapss_classification()
    leads = lead_times()
    fig_lead_time(leads)
    fig_early_alerts()


if __name__ == "__main__":
    main()
