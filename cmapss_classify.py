"""Step 2: warn when an engine will fail within 30 cycles. Random forest vs logistic regression.

Engines are split 80/20 by engine. Every held-out cycle is scored as:
1 = the engine fails within HORIZON cycles, 0 = it does not.
The script counts caught failures, missed failures, false alarms, recall and precision.
"""
import csv

from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.cmapss import make_models, prepare, rolling_features, rul_labels
from src.common import HORIZON, RESULTS, WINDOW


def main():
    fit_rows, held_rows, keep = prepare("FD001", n_regimes=1)

    # Labels: 1 when remaining life is at most HORIZON cycles.
    y_fit = (rul_labels(fit_rows) <= HORIZON).astype(int)
    y_held = (rul_labels(held_rows) <= HORIZON).astype(int)
    X_fit = rolling_features(fit_rows, keep, WINDOW)
    X_held = rolling_features(held_rows, keep, WINDOW)

    print(f"Task: fail within {HORIZON} cycles? ({WINDOW}-cycle rolling features)")
    print(f"Fit cycles: {len(y_fit)}, positives: {y_fit.sum()}")
    print(f"Held-out cycles: {len(y_held)}, positives: {y_held.sum()}\n")

    rows = []
    print(f"  {'model':21} {'caught':>6} {'missed':>6} {'false':>6} {'recall':>7} {'precision':>9}")
    for name, model in make_models().items():
        model.fit(X_fit, y_fit)
        alert = model.predict(X_held)
        # confusion_matrix with labels [0, 1] gives [[tn, fp], [fn, tp]] in that order.
        _, fp, fn, tp = confusion_matrix(y_held, alert, labels=[0, 1]).ravel()
        r = dict(model=name, caught=int(tp), missed=int(fn), false_alarms=int(fp),
                 recall=round(recall_score(y_held, alert), 3),
                 precision=round(precision_score(y_held, alert, zero_division=0), 3))
        rows.append(r)
        print(f"  {name:21} {r['caught']:6d} {r['missed']:6d} {r['false_alarms']:6d} "
              f"{r['recall']:7.3f} {r['precision']:9.3f}")

    out = RESULTS / "cmapss_classification.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
