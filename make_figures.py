"""Make the report figures from the saved results.

Output: maintenance_results/figures/*.png
Run after run_all.py, since it reads the CSVs that script writes.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.cmapss import (features, load_cmapss, make_models, out_of_fold_alerts, per_engine,
                        test_rul_every_cycle, train_rul, varying_features)
from src.common import HORIZON, RESULTS

FIG = RESULTS / "figures"
TEAL, ORANGE, GREY, BLUE = "#16746b", "#c05428", "#8a8a8a", "#477386"
MODEL_COLORS = {"Logistic regression": BLUE, "Decision tree": GREY, "Random forest": TEAL}


def read_rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG / name}")


def fig_ai4i_rules_vs_models():
    """Failures caught vs false alarms: physics rules against the three AI4I models."""
    rules = read_rows("rule_baseline.csv")
    rule = next(r for r in rules if r["rule"] == "Rules HDF|PWF|OSF")
    models = read_rows("scores.csv")

    names = ["Rules HDF|PWF|OSF"] + [m["Model"] for m in models]
    caught = [int(rule["caught"])] + [int(m["tp"]) for m in models]
    false = [int(rule["false_alarms"])] + [int(m["fp"]) for m in models]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    ax.bar(x - 0.2, caught, 0.4, color=TEAL, label="Failures caught (of 68)")
    ax.bar(x + 0.2, false, 0.4, color=ORANGE, label="False alarms")
    for i, (c, f) in enumerate(zip(caught, false)):
        ax.text(i - 0.2, c + 1, str(c), ha="center", fontsize=9)
        ax.text(i + 0.2, f + 1, str(f), ha="center", fontsize=9)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_title("AI4I test set: physics rules vs ML models")
    ax.set_ylabel("Runs (2,000 in test set)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "fig_ai4i_rules_vs_models.png")


def fig_cmapss_rul_scatter():
    """Predicted vs true remaining life for the 100 test engines."""
    rows = read_rows("cmapss_first_model.csv")
    true = np.array([float(r["true_rul_capped"]) for r in rows])
    pred = np.array([float(r["predicted_rul"]) for r in rows])
    err = np.sqrt(np.mean((pred - true) ** 2))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(true, pred, color=TEAL, s=24, alpha=0.8)
    ax.plot([0, 125], [0, 125], color=GREY, linestyle="--", label="Perfect prediction")
    ax.set_xlabel("True remaining life (cycles, capped at 125)")
    ax.set_ylabel("Predicted remaining life (cycles)")
    ax.set_title(f"C-MAPSS test engines: random forest (RMSE {err:.1f})")
    ax.legend(frameon=False)
    save(fig, "fig_cmapss_rul_scatter.png")


def fig_cmapss_classification():
    """Recall and precision for fail-within-30-cycles, per model."""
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
    ax.set_ylim(0, 1)
    ax.set_title("C-MAPSS: fail within 30 cycles (test set, every cycle)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_cmapss_classification.png")


def lead_times():
    """Lead time (RUL at first alert) per engine, for both evaluations."""
    train, test, rul_key = load_cmapss()
    rul_train = train_rul(train)
    y_train = (rul_train <= HORIZON).astype(int)
    keep = varying_features(train)
    X_train = features(train, keep)
    groups = train[:, 0]
    rul_test = test_rul_every_cycle(test, rul_key)
    X_test = features(test, keep)

    leads = {}
    for name in make_models():
        alert_cv = out_of_fold_alerts(X_train, y_train, groups, name)
        cv = per_engine(train[:, 0], rul_train, alert_cv)
        model = make_models()[name]
        model.fit(X_train, y_train)
        te = per_engine(test[:, 0], rul_test, model.predict(X_test))
        leads[name] = {
            "Training CV": [r["lead"] for r in cv if r["warned"]],
            "Official test": [r["lead"] for r in te if r["warned"]],
        }
        leads[name]["missed"] = {
            "Training CV": sum(not r["warned"] for r in cv),
            "Official test": sum(not r["warned"] for r in te),
        }
    return leads


def fig_lead_time(leads):
    """Distribution of lead time per model, for both evaluations."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, evaluation in zip(axes, ["Training CV", "Official test"]):
        names = list(leads)
        data = [leads[n][evaluation] for n in names]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5)
        for patch, n in zip(bp["boxes"], names):
            patch.set_facecolor(MODEL_COLORS[n])
            patch.set_alpha(0.6)
        labels = [f"{n}\n({leads[n]['missed'][evaluation]} missed)" for n in names]
        ax.set_xticks(range(1, len(names) + 1), labels, fontsize=8)
        ax.axhline(HORIZON, color=ORANGE, linestyle="--", linewidth=1,
                   label=f"{HORIZON}-cycle window")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.set_title(evaluation)
        ax.set_ylabel("Lead time (cycles before failure)")
    fig.suptitle("Warning time at the first alert, per engine (100 engines each)")
    save(fig, "fig_lead_time.png")


def fig_early_alerts():
    """False-alarm cost: early alerts per engine."""
    rows = read_rows("cmapss_leadtime.csv")
    cv = [r for r in rows if r["evaluation"] == "Training CV"]
    te = [r for r in rows if r["evaluation"] == "Official test"]
    names = [r["model"] for r in cv]
    cv_vals = [float(r["early_alerts_per_engine"]) for r in cv]
    te_vals = [float(r["early_alerts_per_engine"]) for r in te]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(names))
    ax.bar(x - 0.2, cv_vals, 0.4, color=BLUE, label="Training CV")
    ax.bar(x + 0.2, te_vals, 0.4, color=TEAL, label="Official test")
    for i, (a, b) in enumerate(zip(cv_vals, te_vals)):
        ax.text(i - 0.2, a + 0.2, f"{a:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.2, b + 0.2, f"{b:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("Early alerts per engine (more than 30 cycles early)")
    ax.set_title("False-alarm cost by model")
    ax.legend(frameon=False)
    save(fig, "fig_early_alerts.png")


def main():
    fig_ai4i_rules_vs_models()
    fig_cmapss_rul_scatter()
    fig_cmapss_classification()
    leads = lead_times()
    fig_lead_time(leads)
    fig_early_alerts()


if __name__ == "__main__":
    main()
