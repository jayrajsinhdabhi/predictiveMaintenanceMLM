"""Step 4: lead time. For each engine, how much warning did the first alert give?

Definitions (HORIZON = 30 cycles, the same window as Step 3):
- Lead time: RUL (cycles left before failure) at the engine's FIRST alert.
- Missed engine: no alert at any cycle before failure.
- Early alert: an alert with RUL > 30. Counted as a false alarm.

Two evaluations, both on 100 engines with known failure points:
1. Training engines, 5-fold cross-validation by engine.
2. The official test engines, using failure points from RUL_FD001.txt.
"""
import csv

import numpy as np

from src.cmapss import (features, load_cmapss, make_models, out_of_fold_alerts, per_engine,
                        summarize, test_rul_every_cycle, train_rul, varying_features)
from src.common import HORIZON, RESULTS


def main():
    train, test, rul_key = load_cmapss()

    rul_train = train_rul(train)
    y_train = (rul_train <= HORIZON).astype(int)
    keep = varying_features(train)
    X_train = features(train, keep)
    groups = train[:, 0]

    rul_test = test_rul_every_cycle(test, rul_key)
    X_test = features(test, keep)

    summaries = []
    for name in make_models():
        alert_cv = out_of_fold_alerts(X_train, y_train, groups, name)
        summaries.append(summarize(name, "Training CV",
                                   per_engine(train[:, 0], rul_train, alert_cv)))

        model = make_models()[name]
        model.fit(X_train, y_train)
        alert_test = model.predict(X_test)
        summaries.append(summarize(name, "Official test",
                                   per_engine(test[:, 0], rul_test, alert_test)))

    for evaluation in ["Training CV", "Official test"]:
        print(f"{evaluation} ({summaries[0]['engines']} engines)")
        print(f"  {'model':21} {'warned':>6} {'missed':>6} {'lead median':>11} "
              f"{'IQR':>9} {'early-alert engines':>20} {'early alerts/engine':>20}")
        for s in summaries:
            if s["evaluation"] != evaluation:
                continue
            print(f"  {s['model']:21} {s['warned']:6d} {s['missed']:6d} "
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
