"""ENGI37926 | AI4I failure classification.
Install: py -3.11 -m pip install numpy scikit-learn matplotlib
Run: py -3.11 predictive_maintenance.py
Offline: place the official ai4i2020.csv beside this file.
"""
import csv
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
SENSORS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
           "Torque [Nm]", "Tool wear [min]"]
SEED = 42


def load_data():
    """Allow-list inputs so failure modes and IDs can never enter the models."""
    local = ROOT / "ai4i2020.csv"
    if local.is_file():
        content = local.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            with ZipFile(io.BytesIO(response.read())) as archive:
                content = archive.read("ai4i2020.csv")
    rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    assert len({r["UDI"] for r in rows}) == len(rows)
    assert {r["Type"] for r in rows} == {"L", "M", "H"}
    X = np.array([[float(r[c]) for c in SENSORS] +
                  [int(r["Type"] == c) for c in ("M", "H")] for r in rows])
    y = np.array([int(r["Machine failure"]) for r in rows])
    assert np.isfinite(X).all() and set(y) == {0, 1}
    return X, y


def operating_point(labels, probabilities):
    """Maximize validation recall subject to at least 50% precision.
    Break ties with precision, then the higher threshold; no test labels used.
    """
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    candidates = np.flatnonzero(precision[:-1] >= 0.50)
    if not len(candidates):
        return 0.50, False
    best = max(candidates, key=lambda i: (recall[i], precision[i], thresholds[i]))
    return float(thresholds[best]), True


def main():
    X, y = load_data()
    train, test = train_test_split(np.arange(len(y)), test_size=0.20,
                                    stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED)),
        "Decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=12,
            class_weight="balanced", random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }
    results = {}
    predicted = {}
    for name, estimator in models.items():
        # Each training row receives a score from a model that did not train on it.
        oof = cross_val_predict(clone(estimator), X[train], y[train], cv=cv,
                                method="predict_proba")[:, 1]
        threshold, feasible = operating_point(y[train], oof)
        estimator.fit(X[train], y[train])
        prob = estimator.predict_proba(X[test])[:, 1]
        alert = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[test], alert, labels=[0, 1]).ravel()
        results[name] = dict(threshold=threshold, precision_floor_met_in_cv=feasible,
            validation_recall=float(recall_score(y[train], oof >= threshold)),
            recall=float(recall_score(y[test], alert)), precision=float(precision_score(
                y[test], alert, zero_division=0)), f1=float(f1_score(y[test], alert)),
            auc=float(roc_auc_score(y[test], prob)), tn=int(tn), fp=int(fp),
            fn=int(fn), tp=int(tp))
        predicted[name] = alert
    # Rank original variables; combine the two indicator contributions for Type.
    imp = models["Random forest"].feature_importances_
    importance = dict(zip(SENSORS + ["Product type"], map(float, [*imp[:5], sum(imp[5:])])))
    tree = models["Decision tree"]
    sample = next(i for i, a in enumerate(predicted["Decision tree"]) if a == 1)
    values = X[test[sample]]
    features = SENSORS + ["Type M", "Type H"]
    path = []
    for node in tree.decision_path([values]).indices:
        col = tree.tree_.feature[node]
        if col >= 0:
            bound = tree.tree_.threshold[node]
            path.append(f"{features[col]} {'<=' if values[col] <= bound else '>'} {bound:.2f}")
    summary = dict(rows=len(y), failures=int(y.sum()), train=len(train), test=len(test),
        train_failures=int(y[train].sum()), test_failures=int(y[test].sum()),
        models=results, importance=importance, example_path=path,
        example_failure=int(y[test[sample]]), train_corr=np.corrcoef(X[train,:5].T).tolist(),
        train_quartiles=np.percentile(X[train,:5],[25,50,75],axis=0).tolist())
    out = ROOT / "maintenance_results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", *next(iter(results.values()))])
        writer.writeheader()
        for name, metrics in results.items():
            writer.writerow({"Model": name, **metrics})
            print(f"{name:21} recall {metrics['recall']:.3f}  precision {metrics['precision']:.3f}  F1 {metrics['f1']:.3f}  AUC {metrics['auc']:.3f}")
    names = sorted(importance, key=importance.get)
    fig, ax = plt.subplots(figsize=(7,3.4))
    ax.barh(names,[importance[n] for n in names],color="#16746b")
    ax.set_xlabel("Share of impurity decrease")
    fig.tight_layout()
    fig.savefig(out / "importance.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(9,5))
    for i, sensor in enumerate(SENSORS):
        ax = axes.flat[i]
        ax.hist(X[train,i], bins=24, color="#16746b")
        ax.set_title(sensor, fontsize=10)
    axes.flat[5].bar(["Normal","Failure"],np.bincount(y[train]),color=["#477386","#c05428"])
    axes.flat[5].set_title("Training class counts",fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "distributions.png", dpi=150)
    plt.close(fig)
    print(f"Results saved in {out}")


if __name__ == "__main__":
    main()
