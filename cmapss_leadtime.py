"""Step 3: warning time and false alarms, random forest vs logistic regression.

Engines are split 80/20 by engine. The held-out engines all run to failure, so each one
can be checked for warning time. Every held-out cycle is scored.
- Lead time: cycles before failure at the engine's first alert.
- Missed engine: an engine that came within HORIZON cycles of failure but got no alert.
- Early alert: an alert more than HORIZON cycles before failure, counted per engine.

Writes cmapss_leadtime.csv (one summary row per model) and cmapss_engine_leads.csv
(one row per held-out engine).
"""
import csv

from src.cmapss import make_models, per_engine, prepare, rolling_features, rul_labels, summarize
from src.common import HORIZON, RESULTS, WINDOW


def write_csv(path, rows):
    """Write a list of dictionaries to a CSV file, one column per key."""
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def main():
    fit_rows, held_rows, keep = prepare("FD001", n_regimes=1)

    y_fit = (rul_labels(fit_rows) <= HORIZON).astype(int)
    rul_held = rul_labels(held_rows)  # kept as real values, not labels, for lead times
    X_fit = rolling_features(fit_rows, keep, WINDOW)
    X_held = rolling_features(held_rows, keep, WINDOW)

    summaries, engine_rows = [], []
    for name, model in make_models().items():
        model.fit(X_fit, y_fit)
        # Compare each engine's alerts with its true remaining life.
        rows = per_engine(held_rows[:, 0], rul_held, model.predict(X_held))
        summaries.append(summarize(name, rows))
        engine_rows += [dict(model=name, **r) for r in rows]

    print(f"Held-out engines: {summaries[0]['engines_in_window']} (all run to failure)\n")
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
