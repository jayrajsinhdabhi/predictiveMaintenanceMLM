"""Robustness check: does the model still work when operating conditions change?

FD001 has one operating condition. FD002 has six. Three cases:
1. FD001 -> FD001 (the original setup)
2. FD002 -> FD002 (the model sees all six conditions in training)
3. FD001 -> FD002 (the model is trained on one condition and tested on six)

For each case, reports the RUL regression (RMSE, NASA score, scored at each test
engine's last cycle) and the fail-within-30-cycles classifier (recall, precision,
scored at every test cycle).
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import precision_score, recall_score

from src.cmapss import features, nasa_score, test_last_rows, test_rul_every_cycle, train_rul, varying_features
from src.common import DATA_CMAPSS, HORIZON, RESULTS, RUL_CAP, SEED


def load(sub):
    train = np.loadtxt(DATA_CMAPSS / f"train_{sub}.txt")
    test = np.loadtxt(DATA_CMAPSS / f"test_{sub}.txt")
    rul_key = np.loadtxt(DATA_CMAPSS / f"RUL_{sub}.txt")
    return train, test, rul_key


def evaluate(label, train_sub, test_sub, keep_from_train):
    train, _, _ = load(train_sub)
    _, test, rul_key = load(test_sub)
    keep = varying_features(keep_from_train)
    X_train = features(train, keep)

    # Regression: RUL at each test engine's last cycle
    y_reg = np.minimum(train_rul(train), RUL_CAP)
    last = test_last_rows(test)
    X_last = features(test[last], keep)
    y_last = np.minimum(rul_key, RUL_CAP)
    reg = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                random_state=SEED, n_jobs=-1).fit(X_train, y_reg)
    pred = np.clip(reg.predict(X_last), 0, RUL_CAP)
    rmse = float(np.sqrt(np.mean((pred - y_last) ** 2)))
    score = nasa_score(pred, y_last)

    # Classification: fail within HORIZON cycles, at every test cycle
    y_tr = (train_rul(train) <= HORIZON).astype(int)
    y_te = (test_rul_every_cycle(test, rul_key) <= HORIZON).astype(int)
    clf = RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
                                 class_weight="balanced_subsample", random_state=SEED,
                                 n_jobs=-1).fit(X_train, y_tr)
    alert = clf.predict(features(test, keep))
    recall = recall_score(y_te, alert)
    precision = precision_score(y_te, alert, zero_division=0)

    row = dict(case=label, train=train_sub, test=test_sub, rmse=rmse, nasa_score=score,
               classify_recall=recall, classify_precision=precision,
               test_positives_share=float(y_te.mean()))
    print(f"  {label:34} RMSE {rmse:6.1f}  NASA {score:10.0f}  "
          f"recall {recall:.3f}  precision {precision:.3f}")
    return row


def main():
    train1, _, _ = load("FD001")
    keep_fd001 = varying_features(train1)

    rows = [
        evaluate("1. FD001 -> FD001", "FD001", "FD001", train1),
        evaluate("2. FD002 -> FD002", "FD002", "FD002", load("FD002")[0]),
        evaluate("3. FD001 -> FD002 (transfer)", "FD001", "FD002", train1),
    ]
    print(f"\nFD001 feature mask kept {keep_fd001.sum()} of {keep_fd001.size} columns; "
          f"the transfer case uses the same mask.")

    out = RESULTS / "generalization.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
