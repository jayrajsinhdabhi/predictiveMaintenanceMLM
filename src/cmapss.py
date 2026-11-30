"""C-MAPSS loading, engine split, regime normalization, causal rolling features, models,
and lead-time summaries.

Row layout: 0 engine id, 1 cycle, 2-4 operating settings, 5-25 sensors (21).
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import DATA_CMAPSS, HORIZON, SEED, TEST_FRACTION, WINDOW


def split_engines(rows, test_fraction=TEST_FRACTION, seed=SEED):
    """Split by engine: every cycle of an engine goes to one side, never both.
    Returns (fit rows, held-out rows)."""
    engines = np.unique(rows[:, 0])
    shuffled = np.random.default_rng(seed).permutation(engines)
    held_out = shuffled[:int(round(len(engines) * test_fraction))]
    mask = np.isin(rows[:, 0], held_out)
    return rows[~mask], rows[mask]


def varying_features(rows):
    """Mask over the 24 settings-and-sensor columns that change in the rows.
    Columns that never change carry no information, so they are dropped."""
    return rows[:, 2:].std(axis=0) > 0


class RegimeNormalizer:
    """Standardize each sensor within its operating regime.

    Regimes come from K-means on the three operating settings. Statistics are fitted on
    the fit rows only, then applied to any rows. n_regimes=1 is plain standardization.
    Operating settings are never changed, since they define the regime.
    """
    def __init__(self, n_regimes, keep, seed=SEED):
        self.n_regimes = n_regimes
        self.sensor_cols = np.flatnonzero(keep[3:]) + 5
        self.seed = seed

    def _regime(self, rows):
        if self.n_regimes == 1:
            return np.zeros(len(rows), dtype=int)
        return self.kmeans_.predict(rows[:, 2:5])

    def fit(self, rows):
        if self.n_regimes > 1:
            self.kmeans_ = KMeans(n_clusters=self.n_regimes, n_init=10,
                                  random_state=self.seed).fit(rows[:, 2:5])
        regime = self._regime(rows)
        sensors = rows[:, self.sensor_cols]
        self.stats_ = {r: (sensors[regime == r].mean(axis=0), sensors[regime == r].std(axis=0))
                       for r in np.unique(regime)}
        return self

    def transform(self, rows):
        out = rows.copy()
        regime = self._regime(rows)
        sensors = rows[:, self.sensor_cols]
        for r, (mu, sd) in self.stats_.items():
            m = regime == r
            out[np.ix_(m, self.sensor_cols)] = (sensors[m] - mu) / np.where(sd > 0, sd, 1.0)
        return out


def prepare(sub, n_regimes, keep=None):
    """Load one C-MAPSS dataset, split its engines 80/20, and normalize sensors by regime.

    Returns (fit rows, held-out rows, keep mask). Pass the FD001 keep mask when preparing
    FD002 so both datasets use the same columns.
    """
    rows = np.loadtxt(DATA_CMAPSS / f"train_{sub}.txt")
    fit_rows, held_rows = split_engines(rows)
    if keep is None:
        keep = varying_features(fit_rows)
    norm = RegimeNormalizer(n_regimes, keep).fit(fit_rows)
    return norm.transform(fit_rows), norm.transform(held_rows), keep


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


def rul_labels(rows):
    """RUL for every row = this engine's last cycle - this cycle (last row = 0).
    Works on any set of complete run-to-failure engines."""
    rul = np.empty(len(rows))
    for engine in np.unique(rows[:, 0]):
        m = rows[:, 0] == engine
        rul[m] = rows[m, 1].max() - rows[m, 1]
    return rul


def make_models():
    """The two classifiers we report: random forest (main model) and logistic regression (course comparison)."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }


def require_consecutive(alert, engine_ids, cycles, k):
    """Alert only when this cycle and the previous k-1 cycles of the same engine all alerted.
    Causal: each decision uses only that engine's past and current cycles."""
    out = np.zeros(len(alert), dtype=int)
    for engine in np.unique(engine_ids):
        idx = np.flatnonzero(engine_ids == engine)
        idx = idx[np.argsort(cycles[idx])]
        run = np.convolve(alert[idx].astype(int), np.ones(k, dtype=int))[:len(idx)]
        out[idx] = (run >= k).astype(int)
    return out


def per_engine(engine_ids, rul, alert):
    """Lead time and early alerts for every engine.

    - has_window: True if the engine's history reaches within HORIZON cycles of failure.
    - warned: True if an alert fired at any cycle for this engine.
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
