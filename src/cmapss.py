"""C-MAPSS (FD001) loading, labels, causal rolling features, models, and evaluation helpers.

Row layout: 0 engine id, 1 cycle, 2-4 operating settings, 5-25 sensors (21).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.common import DATA_CMAPSS, HORIZON, SEED, WINDOW

RAW_COL_NAMES = [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]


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


def feature_names(keep):
    """Names of the kept raw columns."""
    return [name for name, ok in zip(RAW_COL_NAMES, keep) if ok]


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


def nasa_score(pred, true):
    """Official C-MAPSS score. Predicting too late (d > 0) is penalized more than
    predicting too early (d < 0), because a late warning is the costlier mistake."""
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


class SingleSensorRule(BaseEstimator, ClassifierMixin):
    """Simple baseline: alert when ONE sensor crosses a fixed threshold.

    Fitted on training data only: picks the single feature (among the first
    n_candidates columns, so it only looks at raw sensors by default) and
    threshold that maximize training F1.
    """
    def __init__(self, n_candidates=None, col_names=None):
        self.n_candidates = n_candidates
        self.col_names = col_names

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        n_cols = self.n_candidates if self.n_candidates is not None else X.shape[1]
        best = (-1.0, 0, 1, 0.0)
        for col in range(n_cols):
            vals = X[:, col]
            if np.std(vals) == 0:
                continue
            direction = 1 if np.corrcoef(vals, y)[0, 1] >= 0 else -1
            signed = direction * vals
            for thr in np.quantile(signed, np.linspace(0.50, 0.98, 49)):
                pred = (signed >= thr).astype(int)
                score = f1_score(y, pred, zero_division=0)
                if score > best[0]:
                    best = (score, col, direction, float(direction * thr))
        self.best_f1_, self.col_, self.direction_, self.threshold_ = best
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        vals = X[:, self.col_]
        # Logistic squash of signed distance from threshold for ROC-AUC ranking
        scale = np.std(vals) or 1.0
        z = np.clip(self.direction_ * (vals - self.threshold_) / scale, -30, 30)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        vals = X[:, self.col_]
        if self.direction_ == 1:
            return (vals >= self.threshold_).astype(int)
        return (vals <= self.threshold_).astype(int)

    def describe(self):
        name = (self.col_names[self.col_] if self.col_names is not None
                else f"feature_{self.col_}")
        op = ">=" if self.direction_ == 1 else "<="
        return f"{name} {op} {self.threshold_:.2f}"


def make_models(n_raw_features=None, col_names=None):
    """Single-sensor rule baseline plus the three course classifiers."""
    return {
        "Single-sensor rule": SingleSensorRule(n_candidates=n_raw_features, col_names=col_names),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "Decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=12,
            class_weight="balanced", random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }


def out_of_fold_alerts(X, y, groups, name, n_raw_features=None, col_names=None):
    """Each engine's alerts come from a model that never saw that engine."""
    alert = np.zeros(len(y), dtype=int)
    for train_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups):
        model = make_models(n_raw_features, col_names)[name]
        model.fit(X[train_idx], y[train_idx])
        alert[val_idx] = model.predict(X[val_idx])
    return alert


def per_engine(engine_ids, rul, alert):
    """Lead time and early-alert count for every engine.

    - has_window: True if the engine's observed history reaches within HORIZON cycles
      of failure (all 100 in Training CV; only the 25 near-failure engines in Official test).
    - warned: True if an alert fired at any observed cycle for this engine.
    - lead: RUL at the first alert (largest RUL among alerted cycles).
    - early_alerts: count of alerts with RUL > HORIZON (false-alarm cost across the fleet).
    """
    rows = []
    for engine in np.unique(engine_ids):
        m = engine_ids == engine
        r, a = rul[m], alert[m].astype(bool)
        has_window = bool((r <= HORIZON).any())
        warned = bool(a.any())
        rows.append(dict(
            has_window=has_window,
            warned=warned,
            lead=float(r[a].max()) if warned else np.nan,
            early_alerts=int((a & (r > HORIZON)).sum()),
        ))
    return rows


def summarize(name, evaluation, rows):
    """Summarize lead time on in-window engines and early alerts across all engines."""
    in_window = [r for r in rows if r["has_window"]]
    warned_in_window = [r for r in in_window if r["warned"]]
    leads = np.array([r["lead"] for r in warned_in_window])
    return dict(
        evaluation=evaluation, model=name,
        engines_total=len(rows),
        engines_in_window=len(in_window),
        warned=len(warned_in_window),
        missed=len(in_window) - len(warned_in_window),
        lead_median=float(np.median(leads)) if len(leads) else np.nan,
        lead_p25=float(np.percentile(leads, 25)) if len(leads) else np.nan,
        lead_p75=float(np.percentile(leads, 75)) if len(leads) else np.nan,
        engines_with_early_alerts=sum(1 for r in rows if r["early_alerts"] > 0),
        early_alerts_per_engine=round(float(np.mean([r["early_alerts"] for r in rows])), 2),
    )
