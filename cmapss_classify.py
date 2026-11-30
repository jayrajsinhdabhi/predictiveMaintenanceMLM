"""Step 3: C-MAPSS as classification, using only methods from class.

Question for each engine cycle: will this engine fail within H cycles? (yes = 1, no = 0)
Inputs: the 3 operating settings and the sensors at that one cycle.
Models: the same three classifiers and settings used on AI4I.
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cmapss_baseline import DATA, SEED, train_rul
from predictive_maintenance import ROOT

HORIZON = 30   # "fails within 30 cycles" counts as a positive


def test_rul_every_cycle(test, rul_key):
    """Remaining life at EVERY test cycle. The key gives each engine's RUL at its last cycle,
    so an earlier cycle c has RUL = key + (last cycle - c)."""
    rul = np.empty(len(test))
    for i, engine in enumerate(np.unique(test[:, 0])):
        rows = test[:, 0] == engine
        last = test[rows, 1].max()
        rul[rows] = rul_key[i] + (last - test[rows, 1])
    return rul


def main():
    train = np.loadtxt(DATA / "train_FD001.txt")
    test = np.loadtxt(DATA / "test_FD001.txt")
    rul_key = np.loadtxt(DATA / "RUL_FD001.txt")

    y_train = (train_rul(train) <= HORIZON).astype(int)
    y_test = (test_rul_every_cycle(test, rul_key) <= HORIZON).astype(int)

    features = train[:, 2:]
    keep = features.std(axis=0) > 0
    X_train = features[:, keep]
    X_test = test[:, 2:][:, keep]

    print(f"Task: fail within {HORIZON} cycles?")
    print(f"Training rows: {len(y_train)}, positives: {y_train.sum()} ({y_train.mean():.1%})")
    print(f"Test rows: {len(y_test)}, positives: {y_test.sum()} ({y_test.mean():.1%})")

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "Decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=12,
            class_weight="balanced", random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }

    rows = []
    print(f"\n  {'model':21} {'caught':>6} {'missed':>6} {'false':>6} "
          f"{'recall':>7} {'precision':>9} {'F1':>6} {'AUC':>6}")
    for name, model in models.items():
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

    out = ROOT / "maintenance_results" / "cmapss_classification.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
