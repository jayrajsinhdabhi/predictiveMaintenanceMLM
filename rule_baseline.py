"""Step 1: physics-rule baseline on AI4I.

No training. The rules flag a run directly from its sensor values, then we score
them on the SAME 2,000-run test split the ML models use, so the numbers compare fairly.
"""
import csv
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from predictive_maintenance import ROOT, SEED, load_data

# Column order of X returned by load_data():
# 0 air temp, 1 process temp, 2 rpm, 3 torque, 4 tool wear, 5 is_M, 6 is_H
# Product type L is the case where both indicators are 0.


def rule_flags(X):
    """Return one boolean array per rule. True means the rule says 'this run fails'."""
    air, process, rpm, torque, wear = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
    is_M, is_H = X[:, 5] == 1, X[:, 6] == 1

    # Heat dissipation failure: small temperature difference AND low speed
    hdf = ((process - air) < 8.6) & (rpm < 1380)

    # Power failure: power in watts = torque * angular speed (rad/s), outside 3500-9000 W
    power = torque * rpm * 2 * np.pi / 60
    pwf = (power < 3500) | (power > 9000)

    # Overstrain failure: wear * torque above a limit that depends on product type
    limit = np.where(is_H, 13000, np.where(is_M, 12000, 11000))
    osf = (wear * torque) > limit

    # Tool wear failure: the tool-wear window where failures cluster (random within it)
    twf_window = (wear >= 200) & (wear <= 240)

    return {"HDF": hdf, "PWF": pwf, "OSF": osf, "TWF window": twf_window}


def score(name, alert, y_true):
    tn, fp, fn, tp = confusion_matrix(y_true, alert, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return dict(rule=name, alerts=int(alert.sum()), caught=int(tp), missed=int(fn),
                false_alarms=int(fp), recall=recall, precision=precision)


def main():
    X, y = load_data()

    # Sanity check 1: the rules applied to the FULL dataset.
    # Earlier, on the raw CSV, these matched 115 / 95 / 98 flagged runs.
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

    out = ROOT / "maintenance_results" / "rule_baseline.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
