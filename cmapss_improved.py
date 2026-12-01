"""Step 5: the improved model. Train on FD001 and FD002 together, with a tuned alert rule.

How it works:
1. Split each dataset's engines 80/20 by engine (fit engines and held-out engines).
2. Tune on the fit engines only, with 5-fold GroupKFold by engine. The settings are:
   random forest min_samples_leaf (2 or 10), alerts required in a row (1, 2 or 3), and
   alert threshold (0.10 to 0.90). Keep out-of-fold precision at or above PRECISION_FLOOR
   and maximize recall.
3. Refit on all fit engines and score each held-out set once, with the chosen settings.

For comparison, the current method (FD001 only, threshold 0.5, one alert is enough) and
the FD001-only model without regime normalization are scored on the same held-out engines.
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import GroupKFold

from src.cmapss import per_engine, prepare, require_consecutive, rolling_features, rul_labels, summarize
from src.common import HORIZON, RESULTS, SEED, WINDOW

PRECISION_FLOOR = 0.80   # tuning keeps out-of-fold precision at or above this
LEAVES = [2, 10]         # candidate min_samples_leaf values for the forest
KS = [1, 2, 3]           # candidate numbers of alerts required in a row
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)  # candidate alert thresholds
FD002_ID_OFFSET = 1000   # FD001 and FD002 both number engines from 1; the offset keeps ids distinct


def forest(leaf):
    """Random forest with the project's settings; leaf size is the only tuned parameter."""
    return RandomForestClassifier(n_estimators=160, min_samples_leaf=leaf,
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)


def pack(rows, keep, offset=0):
    """Features, labels, engine ids (shifted by offset), and cycle numbers for a set of rows."""
    X = rolling_features(rows, keep, WINDOW)
    y = (rul_labels(rows) <= HORIZON).astype(int)  # 1 = fails within HORIZON cycles
    return X, y, rows[:, 0] + offset, rows[:, 1]


def out_of_fold(X, y, ids, leaf):
    """Predicted failure probability for every row, from a model that never saw its engine."""
    probs = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(X, y, ids):
        probs[va] = forest(leaf).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return probs


def tune(X, y, ids, cycles):
    """Grid search over leaf size, alerts in a row, and threshold, on out-of-fold results.
    Returns the setting with the highest recall whose precision is at least PRECISION_FLOOR."""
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
    """Score one model on one held-out set. Returns a summary row and per-engine rows."""
    X, y, ids, cycles = pack(rows, keep)
    alert = require_consecutive((model.predict_proba(X)[:, 1] >= threshold).astype(int),
                                ids, cycles, k)
    _, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    rul = rul_labels(rows)
    lead = summarize(version, per_engine(ids, rul, alert))
    summary = dict(
        version=version, dataset=dataset,
        caught_cycles=int(tp), missed_cycles=int(fn), false_alarm_cycles=int(fp),
        recall=round(recall_score(y, alert), 3),
        precision=round(precision_score(y, alert, zero_division=0), 3),
        engines=lead["engines_in_window"], engines_warned=lead["warned"],
        lead_median=round(lead["lead_median"], 1),
        early_alerts_per_engine=lead["early_alerts_per_engine"],
    )
    engines = [dict(version=version, dataset=dataset, **r) for r in per_engine(ids, rul, alert)]
    return summary, engines


def fit_and_score(seed=SEED):
    """Run the whole improved-model experiment for one engine split.

    Returns (summary rows, per-engine rows, artifacts). Artifacts hold the fitted models and
    held-out data, for the figures.
    """
    _, _, keep = prepare("FD001", 1, seed=seed)
    fd001_fit, fd001_held, _ = prepare("FD001", 1, keep, seed)
    fd002_fit, fd002_held, _ = prepare("FD002", 6, keep, seed)
    fd002_plain_held = prepare("FD002", 1, keep, seed)[1]  # FD002 without regime normalization

    # Pool the two fit sets for training. Engine ids are offset so they stay distinct.
    X1, y1, ids1, cyc1 = pack(fd001_fit, keep)
    X2, y2, ids2, cyc2 = pack(fd002_fit, keep, FD002_ID_OFFSET)
    X_pool = np.vstack([X1, X2])
    y_pool = np.concatenate([y1, y2])
    ids_pool = np.concatenate([ids1, ids2])
    cyc_pool = np.concatenate([cyc1, cyc2])

    best = tune(X_pool, y_pool, ids_pool, cyc_pool)
    improved = forest(best["leaf"]).fit(X_pool, y_pool)
    current = forest(2).fit(X1, y1)  # FD001 only, same forest settings as the current method

    summaries, engine_rows = [], []

    def add(*args):
        s, e = score(*args)
        summaries.append(s)
        engine_rows.extend(e)

    add("Current (FD001 only, threshold 0.5)", "FD001 held-out", current, 1, 0.5, fd001_held, keep)
    add("Improved (both datasets, tuned)", "FD001 held-out", improved,
        best["k"], best["threshold"], fd001_held, keep)
    add("FD001 only, no regimes", "FD002 held-out", current, 1, 0.5, fd002_plain_held, keep)
    add("FD001 only, 6 regimes", "FD002 held-out", current, 1, 0.5, fd002_held, keep)
    add("Improved (both datasets, tuned)", "FD002 held-out", improved,
        best["k"], best["threshold"], fd002_held, keep)

    artifacts = dict(best=best, improved=improved, current=current, keep=keep,
                     fd001_held=fd001_held, fd002_held=fd002_held, seed=seed)
    return summaries, engine_rows, artifacts


def main():
    summaries, engine_rows, artifacts = fit_and_score(SEED)
    best = artifacts["best"]

    print(f"Tuned on fit engines only (out-of-fold, precision floor {PRECISION_FLOOR}):")
    print(f"  min_samples_leaf={best['leaf']}, alerts in a row={best['k']}, "
          f"threshold={best['threshold']:.2f}")
    print(f"  out-of-fold recall {best['recall']:.3f}, precision {best['precision']:.3f}\n")

    print(f"  {'version':36} {'dataset':15} {'recall':>6} {'precision':>9} {'false':>6} "
          f"{'warned':>7} {'lead med':>8}")
    for r in summaries:
        warned = f"{r['engines_warned']}/{r['engines']}"
        print(f"  {r['version']:36} {r['dataset']:15} {r['recall']:6.3f} {r['precision']:9.3f} "
              f"{r['false_alarm_cycles']:6d} {warned:>7} {r['lead_median']:8.1f}")

    RESULTS.mkdir(exist_ok=True)
    for name, rows in [("improved_results.csv", summaries), ("improved_engine_leads.csv", engine_rows)]:
        out = RESULTS / name
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
