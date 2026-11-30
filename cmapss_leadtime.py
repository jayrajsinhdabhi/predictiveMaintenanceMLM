"""Step 3: C-MAPSS lead time and early alerts, random forest vs logistic regression.

Evaluated on the 100 official test engines, each scored at every cycle.
- In-window engine: its observed history reaches within HORIZON cycles of failure (25 of 100).
- Lead time: cycles before failure at the engine's first alert.
- Missed engine: an in-window engine that received no alert at all.
- Early alert: an alert more than HORIZON cycles before failure, counted across all 100 engines.

Writes cmapss_leadtime.csv (summary per model) and cmapss_engine_leads.csv (one row per engine).
"""
import csv

import numpy as np

from src.cmapss import (load_cmapss, make_models, per_engine, rolling_features, summarize,
                        test_rul_every_cycle, train_rul, varying_features)
from src.common import HORIZON, RESULTS, WINDOW


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def main():
    train, test, rul_key = load_cmapss()

    y_train = (train_rul(train) <= HORIZON).astype(int)
    keep = varying_features(train)
    X_train = rolling_features(train, keep, window=WINDOW)
    X_test = rolling_features(test, keep, window=WINDOW)
    rul_test = test_rul_every_cycle(test, rul_key)

    summaries, engine_rows = [], []
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        rows = per_engine(test[:, 0], rul_test, model.predict(X_test))
        summaries.append(summarize(name, rows))
        engine_rows += [dict(model=name, **r) for r in rows]

    n_total = len(np.unique(test[:, 0]))
    n_window = summaries[0]["engines_in_window"]
    print(f"Official test: {n_window} engines near failure (within {HORIZON} cycles), "
          f"{n_total} engines total\n")
    print(f"  {'model':21} {'warned':>8} {'missed':>6} {'lead median':>11} {'early alerts/engine':>20}")
    for s in summaries:
        warned = f"{s['warned']}/{s['engines_in_window']}"
        print(f"  {s['model']:21} {warned:>8} {s['missed']:6d} {s['lead_median']:11.1f} "
              f"{s['early_alerts_per_engine']:20.2f}")
    print()

    write_csv(RESULTS / "cmapss_leadtime.csv", summaries)
    write_csv(RESULTS / "cmapss_engine_leads.csv", engine_rows)


if __name__ == "__main__":
    main()
