"""Robustness check: does the failure warning still work when operating conditions change?

FD001 has one operating condition, and FD002 has six. Each case trains a random forest on
one set of engines and scores the held-out 20% of another. Sensors are either standardized
over the whole dataset ("no regimes") or within each operating regime ("6 regimes", FD002 only).

Reports recall and precision for fail-within-30-cycles, scored at every held-out cycle.
This script uses the single-setting alert rule (one alert is enough). The tuned, pooled
model is in cmapss_improved.py.
"""
import csv

from sklearn.metrics import precision_score, recall_score

from src.cmapss import make_models, prepare, rolling_features, rul_labels
from src.common import HORIZON, RESULTS, WINDOW


def evaluate(label, train_set, test_set, keep):
    """Train on the fit rows of train_set and score the held-out rows of test_set."""
    fit_rows = train_set[0]
    held_rows = test_set[1]
    y_fit = (rul_labels(fit_rows) <= HORIZON).astype(int)
    y_held = (rul_labels(held_rows) <= HORIZON).astype(int)

    model = make_models()["Random forest"]
    model.fit(rolling_features(fit_rows, keep, WINDOW), y_fit)
    alert = model.predict(rolling_features(held_rows, keep, WINDOW))

    recall = recall_score(y_held, alert)
    precision = precision_score(y_held, alert, zero_division=0)
    print(f"  {label:34} recall {recall:.3f}  precision {precision:.3f}")
    return dict(case=label, recall=round(recall, 3), precision=round(precision, 3))


def main():
    # Keep the same sensor columns in every case, chosen from FD001.
    _, _, keep = prepare("FD001", n_regimes=1)
    fd001 = prepare("FD001", 1, keep)
    fd002_plain = prepare("FD002", 1, keep)     # FD002, one global standardization
    fd002_regimes = prepare("FD002", 6, keep)   # FD002, standardized within six regimes

    rows = [
        evaluate("1. FD001 -> FD001", fd001, fd001, keep),
        evaluate("2. FD002 -> FD002, no regimes", fd002_plain, fd002_plain, keep),
        evaluate("3. FD002 -> FD002, 6 regimes", fd002_regimes, fd002_regimes, keep),
        evaluate("4. FD001 -> FD002, no regimes", fd001, fd002_plain, keep),
        evaluate("5. FD001 -> FD002, 6 regimes", fd001, fd002_regimes, keep),
    ]

    out = RESULTS / "generalization.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
