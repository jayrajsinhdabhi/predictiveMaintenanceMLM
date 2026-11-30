"""Robustness check: does the failure warning still work when operating conditions change?

FD001 has one operating condition. FD002 has six. Three cases:
1. FD001 -> FD001 (the original setup)
2. FD002 -> FD002 (training sees all six conditions)
3. FD001 -> FD002 (trained on one condition, tested on six)

Uses the same random forest and 10-cycle rolling features as the main test.
Reports recall and precision for fail-within-30-cycles, scored at every test cycle.
"""
import csv

import numpy as np
from sklearn.metrics import precision_score, recall_score

from src.cmapss import make_models, rolling_features, test_rul_every_cycle, train_rul, varying_features
from src.common import DATA_CMAPSS, HORIZON, RESULTS, WINDOW


def load(sub):
    train = np.loadtxt(DATA_CMAPSS / f"train_{sub}.txt")
    test = np.loadtxt(DATA_CMAPSS / f"test_{sub}.txt")
    rul_key = np.loadtxt(DATA_CMAPSS / f"RUL_{sub}.txt")
    return train, test, rul_key


def evaluate(label, train_sub, test_sub):
    train, _, _ = load(train_sub)
    _, test, rul_key = load(test_sub)
    keep = varying_features(train)
    X_train = rolling_features(train, keep, window=WINDOW)
    X_test = rolling_features(test, keep, window=WINDOW)
    y_train = (train_rul(train) <= HORIZON).astype(int)
    y_test = (test_rul_every_cycle(test, rul_key) <= HORIZON).astype(int)

    model = make_models()["Random forest"]
    model.fit(X_train, y_train)
    alert = model.predict(X_test)
    recall = recall_score(y_test, alert)
    precision = precision_score(y_test, alert, zero_division=0)
    print(f"  {label:34} recall {recall:.3f}  precision {precision:.3f}")
    return dict(case=label, recall=round(recall, 3), precision=round(precision, 3))


def main():
    rows = [
        evaluate("1. FD001 -> FD001", "FD001", "FD001"),
        evaluate("2. FD002 -> FD002", "FD002", "FD002"),
        evaluate("3. FD001 -> FD002 (transfer)", "FD001", "FD002"),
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
