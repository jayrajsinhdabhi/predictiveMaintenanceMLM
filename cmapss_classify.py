"""Step 3: C-MAPSS as classification, using only methods from class.

Question for each engine cycle: will this engine fail within H cycles? (yes = 1, no = 0)
Inputs: the 3 operating settings and the sensors at that one cycle.
"""
import csv

import numpy as np
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.cmapss import features, load_cmapss, make_models, test_rul_every_cycle, train_rul, varying_features
from src.common import HORIZON, RESULTS


def main():
    train, test, rul_key = load_cmapss()

    y_train = (train_rul(train) <= HORIZON).astype(int)
    y_test = (test_rul_every_cycle(test, rul_key) <= HORIZON).astype(int)

    keep = varying_features(train)
    X_train = features(train, keep)
    X_test = features(test, keep)

    print(f"Task: fail within {HORIZON} cycles?")
    print(f"Training rows: {len(y_train)}, positives: {y_train.sum()} ({y_train.mean():.1%})")
    print(f"Test rows: {len(y_test)}, positives: {y_test.sum()} ({y_test.mean():.1%})")

    rows = []
    print(f"\n  {'model':21} {'caught':>6} {'missed':>6} {'false':>6} "
          f"{'recall':>7} {'precision':>9} {'F1':>6} {'AUC':>6}")
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        alert = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, alert, labels=[0, 1]).ravel()
        r = dict(model=name, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                 recall=recall_score(y_test, alert), precision=precision_score(
                     y_test, alert, zero_division=0), f1=f1_score(y_test, alert),
                 auc=roc_auc_score(y_test, prob))
        rows.append(r)
        print(f"  {name:21} {r['tp']:6d} {r['fn']:6d} {r['fp']:6d} "
              f"{r['recall']:7.3f} {r['precision']:9.3f} {r['f1']:6.3f} {r['auc']:6.3f}")

    out = RESULTS / "cmapss_classification.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
