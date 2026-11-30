"""Step 4: lead time. For each engine, how much warning did the first alert give?

Definitions (HORIZON = 30 cycles, the same window as Step 3):
- Lead time: RUL (cycles left before failure) at the engine's FIRST alert.
  RUL falls over time, so the first alert is the alert with the largest RUL.
- Missed engine: no alert at any cycle before failure. The team gets no warning.
- Early alert: an alert with RUL > 30. Counted as a false alarm, since it is more than
  30 cycles from failure. It still gives lead time, but it is extra work for the team.

Two evaluations, both on 100 engines with known failure points:
1. Training engines, 5-fold cross-validation by engine.
2. The official test engines. Each test engine's failure point is known from
   RUL_FD001.txt, so its lead time can be measured too.
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cmapss_baseline import DATA, SEED, train_rul
from cmapss_classify import HORIZON, test_rul_every_cycle
from predictive_maintenance import ROOT


def make_models():
    """The same three classifiers and settings as Steps 3 and AI4I."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "Decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=12,
            class_weight="balanced", random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }


def out_of_fold_alerts(X, y, groups, name):
    """Each engine's alerts come from a model that never saw that engine."""
    alert = np.zeros(len(y), dtype=int)
    for train_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups):
        model = make_models()[name]
        model.fit(X[train_idx], y[train_idx])
        alert[val_idx] = model.predict(X[val_idx])
    return alert


def per_engine(engine_ids, rul, alert):
    """Lead time and early-alert count for every engine."""
    rows = []
    for engine in np.unique(engine_ids):
        m = engine_ids == engine
        r, a = rul[m], alert[m].astype(bool)
        warned = bool(a.any())
        rows.append(dict(
            warned=warned,
            lead=float(r[a].max()) if warned else np.nan,   # largest RUL = earliest alert
            early_alerts=int((a & (r > HORIZON)).sum()),
        ))
    return rows


def summarize(name, evaluation, rows):
    warned = [r for r in rows if r["warned"]]
    leads = np.array([r["lead"] for r in warned])
    return dict(
        evaluation=evaluation, model=name, engines=len(rows),
        warned=len(warned), missed=len(rows) - len(warned),
        lead_median=float(np.median(leads)) if len(leads) else np.nan,
        lead_p25=float(np.percentile(leads, 25)) if len(leads) else np.nan,
        lead_p75=float(np.percentile(leads, 75)) if len(leads) else np.nan,
        first_warning_within_30=int(sum(r["lead"] <= HORIZON for r in warned)),
        engines_with_early_alerts=sum(1 for r in rows if r["early_alerts"] > 0),
        early_alerts_per_engine=round(float(np.mean([r["early_alerts"] for r in rows])), 2),
    )


def main():
    train = np.loadtxt(DATA / "train_FD001.txt")
    test = np.loadtxt(DATA / "test_FD001.txt")
    rul_key = np.loadtxt(DATA / "RUL_FD001.txt")

    rul_train = train_rul(train)
    y_train = (rul_train <= HORIZON).astype(int)
    features = train[:, 2:]
    keep = features.std(axis=0) > 0
    X_train = features[:, keep]
    groups = train[:, 0]

    rul_test = test_rul_every_cycle(test, rul_key)
    X_test = test[:, 2:][:, keep]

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

    out = ROOT / "maintenance_results" / "cmapss_leadtime.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
