"""Step 4: lead time and early alerts, comparing a single-sensor rule against
the three course classifiers with causal 10-cycle rolling features.

Definitions (HORIZON = 30 cycles, the same window as Step 3):
- In-window engine: an engine whose observed history reaches RUL <= 30.
  (All 100 engines in Training CV; the 25 near-failure engines in Official test.)
- Lead time: RUL (cycles left before failure) at the engine's FIRST alert.
- Missed engine: an in-window engine that received NO alert at all.
  Test engines cut off more than 30 cycles before failure are NOT counted as missed.
- Early alert: an alert with RUL > 30, counted across all 100 engines as false-alarm cost.
"""
import csv

from src.cmapss import (feature_names, load_cmapss, make_models, out_of_fold_alerts,
                        per_engine, rolling_features, summarize, test_rul_every_cycle,
                        train_rul, varying_features)
from src.common import HORIZON, RESULTS, WINDOW


def main():
    train, test, rul_key = load_cmapss()

    rul_train = train_rul(train)
    y_train = (rul_train <= HORIZON).astype(int)
    keep = varying_features(train)
    col_names = feature_names(keep)
    n_raw = len(col_names)
    X_train = rolling_features(train, keep, window=WINDOW)
    groups = train[:, 0]

    rul_test = test_rul_every_cycle(test, rul_key)
    X_test = rolling_features(test, keep, window=WINDOW)

    summaries = []
    for name in make_models(n_raw_features=n_raw, col_names=col_names):
        alert_cv = out_of_fold_alerts(X_train, y_train, groups, name,
                                      n_raw_features=n_raw, col_names=col_names)
        summaries.append(summarize(name, "Training CV",
                                   per_engine(train[:, 0], rul_train, alert_cv)))

        model = make_models(n_raw_features=n_raw, col_names=col_names)[name]
        model.fit(X_train, y_train)
        alert_test = model.predict(X_test)
        summaries.append(summarize(name, "Official test",
                                   per_engine(test[:, 0], rul_test, alert_test)))

    for evaluation in ["Training CV", "Official test"]:
        sample = next(s for s in summaries if s["evaluation"] == evaluation)
        print(f"{evaluation} ({sample['engines_in_window']} in-window engines, "
              f"{sample['engines_total']} total)")
        print(f"  {'model':21} {'warned':>8} {'missed':>6} {'lead median':>11} "
              f"{'IQR':>9} {'early-alert engines':>20} {'early alerts/engine':>20}")
        for s in summaries:
            if s["evaluation"] != evaluation:
                continue
            warned_str = f"{s['warned']}/{s['engines_in_window']}"
            print(f"  {s['model']:21} {warned_str:>8} {s['missed']:6d} "
                  f"{s['lead_median']:11.1f} {s['lead_p25']:4.0f}-{s['lead_p75']:<4.0f} "
                  f"{s['engines_with_early_alerts']:20d} {s['early_alerts_per_engine']:20.2f}")
        print()

    out = RESULTS / "cmapss_leadtime.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
