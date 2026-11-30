"""C-MAPSS (FD001) loading, labels, causal rolling features, models, and lead-time summaries.

Row layout: 0 engine id, 1 cycle, 2-4 operating settings, 5-25 sensors (21).
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import DATA_CMAPSS, HORIZON, SEED, WINDOW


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
    """Single-cycle features (settings and varying sensors at each cycle)."""
    return rows[:, 2:][:, keep]


def rolling_features(rows, keep, window=WINDOW):
    """Causal rolling features per engine: [raw, trailing mean, trailing change].

    For each engine and cycle t, uses only cycles max(0, t - window + 1) .. t,
    so no future readings ever leak into the current cycle.
    """
    raw = features(rows, keep)
    n_rows, n_cols = raw.shape
    means = np.empty_like(raw)
    trends = np.empty_like(raw)

    for engine in np.unique(rows[:, 0]):
        idx = np.flatnonzero(rows[:, 0] == engine)
        # Ensure chronological order within each engine
        order = np.argsort(rows[idx, 1])
        idx = idx[order]
        vals = raw[idx]
        m = len(vals)

        # Prefix sums for O(m) causal trailing mean
        csum = np.vstack([np.zeros((1, n_cols)), np.cumsum(vals, axis=0)])
        ends = np.arange(1, m + 1)
        starts = np.maximum(0, ends - window)
        lengths = (ends - starts)[:, None]
        means[idx] = (csum[ends] - csum[starts]) / lengths
        trends[idx] = vals - vals[starts]

    return np.hstack([raw, means, trends])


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


def make_models():
    """The two classifiers we report: random forest (main model) and logistic regression (course comparison)."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }


def per_engine(engine_ids, rul, alert):
    """Lead time and early alerts for every engine.

    - has_window: True if the engine's observed history reaches within HORIZON cycles of failure.
    - warned: True if an alert fired at any observed cycle for this engine.
    - lead: RUL at the first alert (largest RUL among alerted cycles).
    - early_alerts: count of alerts with RUL > HORIZON (false-alarm cost).
    """
    rows = []
    for engine in np.unique(engine_ids):
        m = engine_ids == engine
        r, a = rul[m], alert[m].astype(bool)
        warned = bool(a.any())
        rows.append(dict(
            engine=int(engine),
            has_window=bool((r <= HORIZON).any()),
            warned=warned,
            lead=float(r[a].max()) if warned else np.nan,
            early_alerts=int((a & (r > HORIZON)).sum()),
        ))
    return rows


def summarize(name, rows):
    """Headline lead-time numbers for one model."""
    in_window = [r for r in rows if r["has_window"]]
    warned = [r for r in in_window if r["warned"]]
    leads = [r["lead"] for r in warned]
    return dict(
        model=name,
        engines_in_window=len(in_window),
        warned=len(warned),
        missed=len(in_window) - len(warned),
        lead_median=float(np.median(leads)) if leads else np.nan,
        early_alerts_per_engine=round(float(np.mean([r["early_alerts"] for r in rows])), 2),
    )
