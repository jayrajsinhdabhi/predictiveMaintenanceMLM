"""Step 1: physics-rule baseline on AI4I.

No training. The rules flag a run directly from its sensor values, then we score
them on the SAME 2,000-run test split the ML models use, so the numbers compare fairly.
"""
import csv

import numpy as np
from sklearn.model_selection import train_test_split

from predictive_maintenance import load_data
from src.common import RESULTS, SEED
from src.rules import rule_flags, score


def main():
    X, y = load_data()

    # Sanity check: the rules applied to the FULL dataset.
    flags = rule_flags(X)
    print("Full dataset (10,000 runs):")
    for name, f in flags.items():
        print(f"  {name:11} flags {int(f.sum()):4d} runs")

    # Same split as predictive_maintenance.py
    train, test = train_test_split(np.arange(len(y)), test_size=0.20,
                                   stratify=y, random_state=SEED)
    flags_test = {k: v[test] for k, v in flags.items()}
    y_test = y[test]

    combos = {
        "HDF only": flags_test["HDF"],
        "PWF only": flags_test["PWF"],
        "OSF only": flags_test["OSF"],
        "Rules HDF|PWF|OSF": flags_test["HDF"] | flags_test["PWF"] | flags_test["OSF"],
        "Rules + TWF window": (flags_test["HDF"] | flags_test["PWF"]
                               | flags_test["OSF"] | flags_test["TWF window"]),
    }
    rows = [score(name, alert.astype(int), y_test) for name, alert in combos.items()]

    print("\nHeld-out test set (2,000 runs, 68 failures):")
    print(f"  {'rule':20} {'alerts':>6} {'caught':>6} {'missed':>6} {'false':>6} "
          f"{'recall':>7} {'precision':>9}")
    for r in rows:
        print(f"  {r['rule']:20} {r['alerts']:6d} {r['caught']:6d} {r['missed']:6d} "
              f"{r['false_alarms']:6d} {r['recall']:7.3f} {r['precision']:9.3f}")

    out = RESULTS / "rule_baseline.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
