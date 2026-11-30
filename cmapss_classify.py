"""Step 2: C-MAPSS fail within 30 cycles? Random forest vs logistic regression.

Each engine cycle is scored: 1 = the engine fails within HORIZON cycles, 0 = it does not.
Reports caught failures, missed failures, false alarms, recall and precision.
"""
import csv

from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.cmapss import (load_cmapss, make_models, rolling_features, test_rul_every_cycle,
                        train_rul, varying_features)
from src.common import HORIZON, RESULTS, WINDOW


def main():
    train, test, rul_key = load_cmapss()

    y_train = (train_rul(train) <= HORIZON).astype(int)
    y_test = (test_rul_every_cycle(test, rul_key) <= HORIZON).astype(int)

    keep = varying_features(train)
    X_train = rolling_features(train, keep, window=WINDOW)
    X_test = rolling_features(test, keep, window=WINDOW)

    print(f"Task: fail within {HORIZON} cycles? ({WINDOW}-cycle rolling features)")
    print(f"Training rows: {len(y_train)}, positives: {y_train.sum()}")
    print(f"Test rows: {len(y_test)}, positives: {y_test.sum()}\n")

    rows = []
    print(f"  {'model':21} {'caught':>6} {'missed':>6} {'false':>6} {'recall':>7} {'precision':>9}")
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        alert = model.predict(X_test)
        _, fp, fn, tp = confusion_matrix(y_test, alert, labels=[0, 1]).ravel()
        r = dict(model=name, caught=int(tp), missed=int(fn), false_alarms=int(fp),
                 recall=round(recall_score(y_test, alert), 3),
                 precision=round(precision_score(y_test, alert, zero_division=0), 3))
        rows.append(r)
        print(f"  {name:21} {r['caught']:6d} {r['missed']:6d} {r['false_alarms']:6d} "
              f"{r['recall']:7.3f} {r['precision']:9.3f}")

    out = RESULTS / "cmapss_classification.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
