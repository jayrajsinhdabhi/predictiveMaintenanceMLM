"""Physics-rule baseline for AI4I 2020.

Each rule uses the same thresholds the simulator used to create the failure labels.
No training is involved.
"""
import numpy as np
from sklearn.metrics import confusion_matrix

# Column order of X from predictive_maintenance.load_data():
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
    """Confusion counts plus recall and precision for one rule's alerts."""
    tn, fp, fn, tp = confusion_matrix(y_true, alert, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return dict(rule=name, alerts=int(alert.sum()), caught=int(tp), missed=int(fn),
                false_alarms=int(fp), recall=recall, precision=precision)
