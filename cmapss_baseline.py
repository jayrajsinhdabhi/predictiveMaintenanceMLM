"""Step 2: C-MAPSS FD001 remaining-useful-life (RUL) regression.

Compares three models on the 100 test engines (each scored at its last recorded cycle):
1. Always-average baseline
2. Random forest using a single cycle's sensors
3. Random forest using causal 10-cycle rolling features (raw + mean + trend)
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.cmapss import (features, load_cmapss, nasa_score, rolling_features,
                        test_last_rows, train_rul, varying_features)
from src.common import RESULTS, RUL_CAP, SEED, WINDOW


def report(name, pred, true):
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    return dict(model=name, rmse=rmse, nasa_score=nasa_score(pred, true))


def main():
    train, test, rul_key = load_cmapss()

    y_train = np.minimum(train_rul(train), RUL_CAP)
    keep = varying_features(train)
    last = test_last_rows(test)
    y_test = np.minimum(rul_key, RUL_CAP)

    # Single-cycle features
    X_train_raw = features(train, keep)
    X_test_raw = features(test[last], keep)

    # Causal rolling features (raw + trailing mean + trailing change over WINDOW cycles)
    X_train_roll = rolling_features(train, keep, window=WINDOW)
    X_test_roll = rolling_features(test, keep, window=WINDOW)[last]

    print(f"Training rows: {len(train)}  |  raw features: {X_train_raw.shape[1]}, "
          f"rolling features (window={WINDOW}): {X_train_roll.shape[1]}")
    print(f"Test engines: {len(last)}  (each scored at its last recorded cycle)")

    rf_raw = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                   random_state=SEED, n_jobs=-1)
    rf_raw.fit(X_train_raw, y_train)
    pred_raw = np.clip(rf_raw.predict(X_test_raw), 0, RUL_CAP)

    rf_roll = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                    random_state=SEED, n_jobs=-1)
    rf_roll.fit(X_train_roll, y_train)
    pred_roll = np.clip(rf_roll.predict(X_test_roll), 0, RUL_CAP)

    naive = np.full(len(y_test), y_train.mean())

    summary = [
        report("Always-average baseline", naive, y_test),
        report("Random forest (single cycle)", pred_raw, y_test),
        report(f"Random forest ({WINDOW}-cycle rolling)", pred_roll, y_test),
    ]

    print(f"\n  {'model':32} {'RMSE (cycles)':>14} {'NASA score':>12}")
    for r in summary:
        print(f"  {r['model']:32} {r['rmse']:14.1f} {r['nasa_score']:12.0f}")

    out = RESULTS / "cmapss_first_model.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["engine", "true_rul_capped", "pred_single_cycle", "predicted_rul"])
        for engine, t, p_raw, p_roll in zip(range(1, len(y_test) + 1), y_test, pred_raw, pred_roll):
            writer.writerow([engine, t, round(float(p_raw), 1), round(float(p_roll), 1)])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
