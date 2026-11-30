"""C-MAPSS (FD001) loading, labels, models, and evaluation helpers.

Row layout: 0 engine id, 1 cycle, 2-4 operating settings, 5-25 sensors (21).
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.common import DATA_CMAPSS, HORIZON, SEED


def load_cmapss():
    """Return (training rows, test rows, true RUL at each test engine's last cycle)."""
    train = np.loadtxt(DATA_CMAPSS / "train_FD001.txt")
    test = np.loadtxt(DATA_CMAPSS / "test_FD001.txt")
    rul_key = np.loadtxt(DATA_CMAPSS / "RUL_FD001.txt")
    return train, test, rul_key


def varying_features(train):
    """Mask over the 24 settings-and-sensor columns that change in training.
    Columns that never change carry no information, so they are dropped."""
    return train[:, 2:].std(axis=0) > 0


def features(rows, keep):
    return rows[:, 2:][:, keep]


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


def test_rul_every_cycle(test, rul_key):
    """Remaining life at EVERY test cycle. The key gives RUL at each engine's last cycle,
    so an earlier cycle c has RUL = key + (last cycle - c)."""
    rul = np.empty(len(test))
    for i, engine in enumerate(np.unique(test[:, 0])):
        rows = test[:, 0] == engine
        last = test[rows, 1].max()
        rul[rows] = rul_key[i] + (last - test[rows, 1])
    return rul


def nasa_score(pred, true):
    """Official C-MAPSS score. Predicting too late (d > 0) is penalized more than
    predicting too early (d < 0), because a late warning is the costlier mistake."""
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def make_models():
    """The same three classifiers and settings as the AI4I script."""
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
    """Lead time and early-alert count for every engine.
    Lead time = RUL at the first alert. RUL falls over time, so the first alert
    is the one with the largest RUL. An alert with RUL > HORIZON is an early alert."""
    rows = []
    for engine in np.unique(engine_ids):
        m = engine_ids == engine
        r, a = rul[m], alert[m].astype(bool)
        warned = bool(a.any())
        rows.append(dict(
            warned=warned,
            lead=float(r[a].max()) if warned else np.nan,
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
