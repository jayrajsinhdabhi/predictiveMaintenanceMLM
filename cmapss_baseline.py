"""Step 1: remaining-useful-life (RUL) regression on C-MAPSS FD001, measured by RMSE.

The engines are split 80/20 by engine. Every held-out cycle is scored, with RUL capped
at 125 cycles. Three predictors are compared:
1. An always-average baseline (predicts the training mean for every cycle).
2. A random forest that sees one cycle's sensors.
3. A random forest that sees 10-cycle rolling features (current reading, trailing mean, trend).
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.cmapss import features, prepare, rolling_features, rul_labels
from src.common import RESULTS, RUL_CAP, SEED, WINDOW


def rmse(pred, true):
    """Root mean squared error: the typical size of a prediction error, in cycles."""
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def main():
    # One dataset, no regime normalization (FD001 has a single operating condition).
    fit_rows, held_rows, keep = prepare("FD001", n_regimes=1)

    # Training and test targets, capped at RUL_CAP as is standard for C-MAPSS.
    y_fit = np.minimum(rul_labels(fit_rows), RUL_CAP)
    y_held = np.minimum(rul_labels(held_rows), RUL_CAP)

    def forest():
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                     random_state=SEED, n_jobs=-1)

    # Model 2: single-cycle features. Predictions are clipped to the valid range.
    rf_raw = forest().fit(features(fit_rows, keep), y_fit)
    pred_raw = np.clip(rf_raw.predict(features(held_rows, keep)), 0, RUL_CAP)

    # Model 3: rolling features.
    rf_roll = forest().fit(rolling_features(fit_rows, keep, WINDOW), y_fit)
    pred_roll = np.clip(rf_roll.predict(rolling_features(held_rows, keep, WINDOW)), 0, RUL_CAP)

    # Model 1: always predict the training mean.
    naive = np.full(len(y_held), y_fit.mean())

    summary = [
        ("Always-average baseline", rmse(naive, y_held)),
        ("Random forest (single cycle)", rmse(pred_raw, y_held)),
        (f"Random forest ({WINDOW}-cycle rolling)", rmse(pred_roll, y_held)),
    ]

    print(f"  {'model':32} {'RMSE (cycles)':>14}")
    for name, value in summary:
        print(f"  {name:32} {value:14.1f}")

    # Save each held-out cycle's true and predicted RUL, for inspection.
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
