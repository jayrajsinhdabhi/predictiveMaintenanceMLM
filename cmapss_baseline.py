"""Step 2: C-MAPSS FD001 remaining-useful-life (RUL) regression.

Each training cycle gets a RUL label. A random forest predicts RUL from one cycle's
sensor readings. Each test engine is scored once, at its last recorded cycle.
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.cmapss import features, load_cmapss, nasa_score, test_last_rows, train_rul, varying_features
from src.common import RESULTS, RUL_CAP, SEED


def report(name, pred, true):
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    return dict(model=name, rmse=rmse, nasa_score=nasa_score(pred, true))


def main():
    train, test, rul_key = load_cmapss()

    y_train = np.minimum(train_rul(train), RUL_CAP)
    keep = varying_features(train)
    X_train = features(train, keep)

    last = test_last_rows(test)
    X_test = features(test[last], keep)
    y_test = np.minimum(rul_key, RUL_CAP)

    print(f"Training rows: {len(train)}  |  features kept: {keep.sum()} of {keep.size}")
    print(f"Test engines: {len(last)}  (each scored at its last recorded cycle)")

    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                  random_state=SEED, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 0, RUL_CAP)

    # Naive baseline: always predict the average training RUL
    naive = np.full(len(y_test), y_train.mean())

    rows = [report("Random forest", pred, y_test), report("Always-average baseline", naive, y_test)]

    print(f"\n  {'model':24} {'RMSE (cycles)':>14} {'NASA score':>12}")
    for r in rows:
        print(f"  {r['model']:24} {r['rmse']:14.1f} {r['nasa_score']:12.0f}")

    out = RESULTS / "cmapss_first_model.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["engine", "true_rul_capped", "predicted_rul"])
        for engine, t, p in zip(range(1, len(y_test) + 1), y_test, pred):
            writer.writerow([engine, t, round(float(p), 1)])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
