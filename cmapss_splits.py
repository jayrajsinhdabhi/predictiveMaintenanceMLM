"""Step 6: repeat the improved-model experiment on several random engine splits.

One held-out set can be lucky or unlucky. Here each split seed gives a different 80/20 split
of the engines, and the whole experiment (tuning included) runs again on each one.
The output shows the spread across splits: the mean, the lowest and the highest value.

Writes split_robustness.csv (one row per split, model, and dataset) and
split_summary.csv (mean, min and max across splits).
"""
import csv

import numpy as np

from cmapss_improved import fit_and_score
from src.common import RESULTS

SEEDS = [42, 1, 2, 3, 4]  # 42 is the seed used for the main results
METRICS = ["recall", "precision", "false_alarm_cycles", "lead_median", "early_alerts_per_engine"]


def main():
    rows = []
    for seed in SEEDS:
        print(f"Split seed {seed} ...", flush=True)
        summaries, _, _ = fit_and_score(seed)
        for s in summaries:
            rows.append(dict(seed=seed, **s))

    # Group rows by (version, dataset) and compute the spread of each metric across seeds.
    groups = {}
    for r in rows:
        groups.setdefault((r["version"], r["dataset"]), []).append(r)
    summary = []
    for (version, dataset), group in groups.items():
        out = dict(version=version, dataset=dataset, splits=len(group))
        for m in METRICS:
            values = np.array([float(g[m]) for g in group])
            out[f"{m}_mean"] = round(float(values.mean()), 3)
            out[f"{m}_min"] = round(float(values.min()), 3)
            out[f"{m}_max"] = round(float(values.max()), 3)
        summary.append(out)

    RESULTS.mkdir(exist_ok=True)
    for name, data in [("split_robustness.csv", rows), ("split_summary.csv", summary)]:
        path = RESULTS / name
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        print(f"Saved {path}")

    print("\nRecall and precision across splits (mean, min to max):")
    for s in summary:
        print(f"  {s['version']:36} {s['dataset']:15} "
              f"recall {s['recall_mean']:.3f} ({s['recall_min']:.3f} to {s['recall_max']:.3f})  "
              f"precision {s['precision_mean']:.3f} ({s['precision_min']:.3f} to {s['precision_max']:.3f})")


if __name__ == "__main__":
    main()
