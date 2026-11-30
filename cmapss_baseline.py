"""Step 1: C-MAPSS FD001 remaining-useful-life (RUL) regression, RMSE only.

Engines are split 80/20 by engine. Each held-out cycle is scored (RUL capped at 125).
Compares three predictors:
1. Always-average baseline
2. Random forest using a single cycle's sensors
3. Random forest using causal 10-cycle rolling features
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.cmapss import features, prepare, rolling_features, rul_labels
from src.common import RESULTS, RUL_CAP, SEED, WINDOW


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def main():
    fit_rows, held_rows, keep = prepare("FD001", n_regimes=1)

    y_fit = np.minimum(rul_labels(fit_rows), RUL_CAP)
    y_held = np.minimum(rul_labels(held_rows), RUL_CAP)

    def forest():
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                     random_state=SEED, n_jobs=-1)

    rf_raw = forest().fit(features(fit_rows, keep), y_fit)
    pred_raw = np.clip(rf_raw.predict(features(held_rows, keep)), 0, RUL_CAP)

    rf_roll = forest().fit(rolling_features(fit_rows, keep, WINDOW), y_fit)
    pred_roll = np.clip(rf_roll.predict(rolling_features(held_rows, keep, WINDOW)), 0, RUL_CAP)

    naive = np.full(len(y_held), y_fit.mean())

    summary = [
        ("Always-average baseline", rmse(naive, y_held)),
        ("Random forest (single cycle)", rmse(pred_raw, y_held)),
        (f"Random forest ({WINDOW}-cycle rolling)", rmse(pred_roll, y_held)),
    ]

    print(f"  {'model':32} {'RMSE (cycles)':>14}")
    for name, value in summary:
        print(f"  {name:32} {value:14.1f}")

    out = RESULTS / "cmapss_first_model.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["engine", "cycle_rul_capped", "pred_single_cycle", "predicted_rul"])
        for engine, t, p_raw, p_roll in zip(held_rows[:, 0], y_held, pred_raw, pred_roll):
            writer.writerow([int(engine), t, round(float(p_raw), 1), round(float(p_roll), 1)])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
