"""C-MAPSS loading, engine split, regime normalization, causal rolling features, models,
and lead-time summaries.

Row layout of every array in this project:
  column 0: engine id, column 1: cycle number, columns 2-4: operating settings,
  columns 5-25: the 21 sensors.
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

    Engines are shuffled with a seeded random generator, then the first
    test_fraction of them are held out. Returns (fit rows, held-out rows).
    """
    engines = np.unique(rows[:, 0])
    shuffled = np.random.default_rng(seed).permutation(engines)
    held_out = shuffled[:int(round(len(engines) * test_fraction))]
    mask = np.isin(rows[:, 0], held_out)
    return rows[~mask], rows[mask]


def varying_features(rows):
    """Mask over the 24 settings-and-sensor columns (2 to 25) that change in the rows.
    A column that never changes carries no information, so it is dropped."""
    return rows[:, 2:].std(axis=0) > 0


class RegimeNormalizer:
    """Standardize each sensor within its operating regime.

    A regime is a group of rows with similar operating settings. K-means on the three
    settings finds the regimes. Means and standard deviations are fitted on the fit rows
    only, then applied to any rows. n_regimes=1 gives plain standardization.
    Operating settings are never changed, since they define the regime.
    """
    def __init__(self, n_regimes, keep, seed=SEED):
        self.n_regimes = n_regimes
        # keep[3:] covers the 21 sensors; +5 converts to column indices of the full rows.
        self.sensor_cols = np.flatnonzero(keep[3:]) + 5
        self.seed = seed

    def _regime(self, rows):
        """Regime label for each row: 0 for everything if n_regimes == 1."""
        if self.n_regimes == 1:
            return np.zeros(len(rows), dtype=int)
        return self.kmeans_.predict(rows[:, 2:5])

    def fit(self, rows):
        """Find regimes (if more than one) and record each regime's sensor mean and std."""
        if self.n_regimes > 1:
            self.kmeans_ = KMeans(n_clusters=self.n_regimes, n_init=10,
                                  random_state=self.seed).fit(rows[:, 2:5])
        regime = self._regime(rows)
        sensors = rows[:, self.sensor_cols]
        self.stats_ = {r: (sensors[regime == r].mean(axis=0), sensors[regime == r].std(axis=0))
                       for r in np.unique(regime)}
        return self

    def transform(self, rows):
        """Return a copy of rows with each sensor standardized by its regime's statistics."""
        out = rows.copy()
        regime = self._regime(rows)
        sensors = rows[:, self.sensor_cols]
        for r, (mu, sd) in self.stats_.items():
            m = regime == r
            # A sensor that is constant within a regime has sd 0; dividing by 1 avoids NaN.
            out[np.ix_(m, self.sensor_cols)] = (sensors[m] - mu) / np.where(sd > 0, sd, 1.0)
        return out


def prepare(sub, n_regimes, keep=None, seed=SEED):
    """Load one C-MAPSS dataset, split its engines 80/20, and normalize sensors by regime.

    Statistics come from the fit engines only, so the held-out engines never influence them.
    Pass the FD001 keep mask when preparing FD002, so both datasets use the same columns.
    Returns (fit rows, held-out rows, keep mask).
    """
    rows = np.loadtxt(DATA_CMAPSS / f"train_{sub}.txt")
    fit_rows, held_rows = split_engines(rows, seed=seed)
    if keep is None:
        keep = varying_features(fit_rows)
    norm = RegimeNormalizer(n_regimes, keep).fit(fit_rows)
    return norm.transform(fit_rows), norm.transform(held_rows), keep


def features(rows, keep):
    """Single-cycle features: the settings and varying sensors at each cycle."""
    return rows[:, 2:][:, keep]


def rolling_features(rows, keep, window=WINDOW):
    """Causal rolling features per engine: [raw, trailing mean, trailing change].

    For cycle t of an engine, the mean and change use only cycles max(0, t-window+1)..t.
    No future reading reaches the current cycle, so nothing leaks from the future.
    """
    raw = features(rows, keep)
    n_rows, n_cols = raw.shape
    means = np.empty_like(raw)
    trends = np.empty_like(raw)

    for engine in np.unique(rows[:, 0]):
        idx = np.flatnonzero(rows[:, 0] == engine)
        # Put this engine's cycles in time order before taking windows.
        order = np.argsort(rows[idx, 1])
        idx = idx[order]
        vals = raw[idx]
        m = len(vals)

        # Prefix sums give each trailing-window mean in constant time per cycle.
        csum = np.vstack([np.zeros((1, n_cols)), np.cumsum(vals, axis=0)])
        ends = np.arange(1, m + 1)
        starts = np.maximum(0, ends - window)
        lengths = (ends - starts)[:, None]
        means[idx] = (csum[ends] - csum[starts]) / lengths
        # Change over the window: current reading minus the reading `window` cycles back.
        trends[idx] = vals - vals[starts]

    return np.hstack([raw, means, trends])


def rul_labels(rows):
    """Remaining useful life for every row: the engine's last cycle minus this cycle.

    The last recorded cycle of each engine has RUL 0. Works on any set of engines that
    run to failure.
    """
    rul = np.empty(len(rows))
    for engine in np.unique(rows[:, 0]):
        m = rows[:, 0] == engine
        rul[m] = rows[m, 1].max() - rows[m, 1]
    return rul


def make_models():
    """The two classifiers in the report.

    Random forest: the main model. It can learn threshold-like rules on the features.
    Logistic regression: the course baseline. Inputs are standardized first.
    class_weight='balanced' counteracts the rarity of failure cycles.
    """
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }


def require_consecutive(alert, engine_ids, cycles, k):
    """Raise an alert only when this cycle and the previous k-1 cycles of the same engine
    all alerted. Each decision uses only the engine's current and past cycles."""
    out = np.zeros(len(alert), dtype=int)
    for engine in np.unique(engine_ids):
        idx = np.flatnonzero(engine_ids == engine)
        idx = idx[np.argsort(cycles[idx])]
        # Convolving with ones(k) counts the alerts in each window of k cycles.
        run = np.convolve(alert[idx].astype(int), np.ones(k, dtype=int))[:len(idx)]
        out[idx] = (run >= k).astype(int)
    return out


def per_engine(engine_ids, rul, alert):
    """Lead time and early alerts for every engine.

    - has_window: True if the engine's history reaches within HORIZON cycles of failure.
    - warned: True if any alert fired for this engine.
    - lead: RUL at the first alert (the largest RUL among alerted cycles).
    - early_alerts: alerts raised more than HORIZON cycles before failure (false-alarm cost).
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
    """Headline lead-time numbers for one model, from the output of per_engine."""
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
