"""Step 2, part 2: label C-MAPSS FD001, train a first remaining-useful-life (RUL) model,
and score it on the 100 test engines.

Each test engine is scored once, at its last recorded cycle, using only data up to that cycle.
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from predictive_maintenance import ROOT

DATA = ROOT / "data" / "cmapss"
RUL_CAP = 125   # standard practice: predictions beyond 125 cycles are treated as 125
SEED = 42

# Column layout of each row:
# 0 engine id, 1 cycle, 2-4 operating settings, 5-25 sensors (21 in total)


def train_rul(train):
    """RUL for every training row = this engine's last cycle - this cycle (last row = 0)."""
    rul = np.empty(len(train))
    for engine in np.unique(train[:, 0]):
        rows = train[:, 0] == engine
        last_cycle = train[rows, 1].max()
        rul[rows] = last_cycle - train[rows, 1]
    return rul


def test_last_rows(test):
    """Index of each test engine's final recorded cycle, in engine-id order."""
    picks = []
    for engine in np.unique(test[:, 0]):
        idx = np.flatnonzero(test[:, 0] == engine)
        picks.append(idx[np.argmax(test[idx, 1])])
    return np.array(picks)


def nasa_score(pred, true):
    """Official C-MAPSS score. Predicting too late (d > 0) is penalized more heavily
    than predicting too early (d < 0), because a late warning is the costlier mistake."""
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def report(name, pred, true):
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    return dict(model=name, rmse=rmse, nasa_score=nasa_score(pred, true))


def main():
    train = np.loadtxt(DATA / "train_FD001.txt")
    test = np.loadtxt(DATA / "test_FD001.txt")
    rul_key = np.loadtxt(DATA / "RUL_FD001.txt")

    y_train = np.minimum(train_rul(train), RUL_CAP)

    # Drop sensors that never change in the training data (they carry no information)
    features = train[:, 2:]
    keep = features.std(axis=0) > 0
    X_train = features[:, keep]

    last = test_last_rows(test)
    X_test = test[last, 2:][:, keep]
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

    out = ROOT / "maintenance_results" / "cmapss_first_model.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["engine", "true_rul_capped", "predicted_rul"])
        for engine, t, p in zip(range(1, len(y_test) + 1), y_test, pred):
            writer.writerow([engine, t, round(float(p), 1)])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
