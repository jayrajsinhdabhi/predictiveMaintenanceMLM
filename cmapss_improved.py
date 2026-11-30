"""Step 5: improved model. Train on FD001 and FD002 together, and tune the alert rule.

Tuning uses only the fit engines (5-fold GroupKFold by engine, both datasets pooled).
Settings tuned: random forest min_samples_leaf (2 or 10), alerts required in a row
(1, 2 or 3), and alert threshold (0.10 to 0.90). Keep out-of-fold precision at or above
PRECISION_FLOOR, and maximize recall. The held-out engines are scored once, with those settings.

The current method (FD001 only, threshold 0.5, one alert is enough) is scored on the same
held-out engines for comparison.
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import GroupKFold

from src.cmapss import per_engine, prepare, require_consecutive, rolling_features, rul_labels, summarize
from src.common import HORIZON, RESULTS, SEED, WINDOW

PRECISION_FLOOR = 0.80
LEAVES = [2, 10]
KS = [1, 2, 3]
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)
FD002_ID_OFFSET = 1000  # engine ids repeat across FD001 and FD002; the offset keeps them distinct


def forest(leaf):
    return RandomForestClassifier(n_estimators=160, min_samples_leaf=leaf,
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)


def pack(rows, keep, offset=0):
    """Rolling features, labels, engine ids, and cycles for one set of rows."""
    X = rolling_features(rows, keep, WINDOW)
    y = (rul_labels(rows) <= HORIZON).astype(int)
    return X, y, rows[:, 0] + offset, rows[:, 1]


def out_of_fold(X, y, ids, leaf):
    probs = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(X, y, ids):
        probs[va] = forest(leaf).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return probs


def tune(X, y, ids, cycles):
    best = None
    for leaf in LEAVES:
        probs = out_of_fold(X, y, ids, leaf)
        for k in KS:
            for thr in THRESHOLDS:
                alert = require_consecutive((probs >= thr).astype(int), ids, cycles, k)
                precision = precision_score(y, alert, zero_division=0)
                recall = recall_score(y, alert)
                if precision >= PRECISION_FLOOR and (best is None or recall > best["recall"]):
                    best = dict(leaf=leaf, k=k, threshold=float(thr),
                                recall=round(recall, 3), precision=round(precision, 3))
    return best


def score(version, dataset, model, k, threshold, rows, keep):
    X, y, ids, cycles = pack(rows, keep)
    alert = require_consecutive((model.predict_proba(X)[:, 1] >= threshold).astype(int),
                                ids, cycles, k)
    _, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    lead = summarize(version, per_engine(ids, rul_labels(rows), alert))
    return dict(
        version=version, dataset=dataset,
        caught_cycles=int(tp), missed_cycles=int(fn), false_alarm_cycles=int(fp),
        recall=round(recall_score(y, alert), 3),
        precision=round(precision_score(y, alert, zero_division=0), 3),
        engines=lead["engines_in_window"], engines_warned=lead["warned"],
        lead_median=round(lead["lead_median"], 1),
        early_alerts_per_engine=lead["early_alerts_per_engine"],
    )


def main():
    _, _, keep = prepare("FD001", 1)
    fd001_fit, fd001_held, _ = prepare("FD001", 1, keep)
    fd002_fit, fd002_held, _ = prepare("FD002", 6, keep)

    X1, y1, ids1, cyc1 = pack(fd001_fit, keep)
    X2, y2, ids2, cyc2 = pack(fd002_fit, keep, FD002_ID_OFFSET)
    X_pool = np.vstack([X1, X2])
    y_pool = np.concatenate([y1, y2])
    ids_pool = np.concatenate([ids1, ids2])
    cyc_pool = np.concatenate([cyc1, cyc2])

    best = tune(X_pool, y_pool, ids_pool, cyc_pool)
    print(f"Tuned on fit engines only (out-of-fold, precision floor {PRECISION_FLOOR}):")
    print(f"  min_samples_leaf={best['leaf']}, alerts in a row={best['k']}, "
          f"threshold={best['threshold']:.2f}")
    print(f"  out-of-fold recall {best['recall']:.3f}, precision {best['precision']:.3f}\n")

    improved = forest(best["leaf"]).fit(X_pool, y_pool)
    current = forest(2).fit(X1, y1)

    rows = []
    for dataset, held in [("FD001 held-out", fd001_held), ("FD002 held-out", fd002_held)]:
        rows.append(score("Current (FD001 only, threshold 0.5)", dataset, current,
                          1, 0.5, held, keep))
        rows.append(score("Improved (both datasets, tuned)", dataset, improved,
                          best["k"], best["threshold"], held, keep))

    print(f"  {'version':36} {'dataset':15} {'recall':>6} {'precision':>9} {'false':>6} "
          f"{'warned':>7} {'lead med':>8}")
    for r in rows:
        warned = f"{r['engines_warned']}/{r['engines']}"
        print(f"  {r['version']:36} {r['dataset']:15} {r['recall']:6.3f} {r['precision']:9.3f} "
              f"{r['false_alarm_cycles']:6d} {warned:>7} {r['lead_median']:8.1f}")

    out = RESULTS / "improved_results.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
