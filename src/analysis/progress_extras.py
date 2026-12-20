"""Extra results for the progress presentation.

1. Confusion matrix of every tuned model on the test set (saved test predictions, each model's own threshold).
2. Accuracy, precision, recall, F1 and ROC-AUC as the feature groups are added one by one
   (logistic regression, tuned and thresholded on the training set only, test set used once per step).

Run:  python -m src.analysis.progress_extras
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE, CATEGORICAL, DATASET, FEATURE_GROUPS, FIGURES, PROCESSED, SPLIT, TABLES, TARGET
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.config import N_SPLITS


def cv_splitter() -> StratifiedKFold:
    """Same splitter as src/models/pipeline.py."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def best_accuracy_threshold(y_true, proba) -> float:
    """Same rule as src/models/pipeline.py: highest accuracy on out-of-fold training probabilities."""
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    return float(grid[np.argmax([accuracy_score(y_true, proba >= t) for t in grid])])

ORDER = ["Logistic Regression", "Linear Discriminant Analysis", "Support Vector Machine", "k-Nearest Neighbours",
         "Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "Gaussian Naive Bayes"]

STEPS = [
    ("Step 1", "Demographics + smoking", ["Demographics", "Smoking"]),
    ("Step 2", "+ wrist accelerometer", ["Wrist accelerometer"]),
    ("Step 3", "+ resting pulse", ["Resting pulse"]),
    ("Step 4", "+ family history", ["Family history"]),
    ("Step 5", "+ diet (24-h recall)", ["Diet (24-h recall)"]),
    ("Step 6", "+ self-reported health and weight", ["Self-reported health and weight"]),
    ("Step 7", "+ blood pressure (final 27)", ["Blood pressure"]),
]


def confusion_matrices() -> pd.DataFrame:
    perf = pd.read_csv(TABLES / "model_performance.csv").set_index("model")
    test = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 12))
    for ax, name in zip(axes.ravel(), ORDER):
        g = test[test.model == name]
        tau = float(perf.loc[name, "Threshold"])
        pred = (g.y_proba >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(g.y_true, pred, labels=[0, 1]).ravel()
        acc = (tp + tn) / len(g)
        rows.append({"model": name, "threshold": tau, "TN": tn, "FP": fp, "FN": fn, "TP": tp, "accuracy": acc,
                     "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                     "f1": 2 * tp / (2 * tp + fp + fn)})
        m = np.array([[tn, fp], [fn, tp]])
        colors = np.array([["#3B6FD9", "#E8668F"], ["#E8668F", "#3B6FD9"]])
        for i in range(2):
            for j in range(2):
                ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=colors[i, j], alpha=0.85 if i == j else 0.55))
                ax.text(j + 0.5, 1.5 - i, str(m[i, j]), ha="center", va="center", fontsize=26, color="white",
                        fontweight="bold")
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5], ["Pred: no MetS", "Pred: MetS"], fontsize=11)
        ax.set_yticks([1.5, 0.5], ["True: no MetS", "True: MetS"], fontsize=11)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        bold = "bold" if name == "Logistic Regression" else "normal"
        ax.set_title(f"{name}\nτ = {tau:.3f} · accuracy {acc:.3f}", fontsize=13, fontweight=bold)
    fig.tight_layout()
    fig.savefig(FIGURES / "f34_confusion_matrices_all.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / "exp_confusion_matrices.csv", index=False)
    return t


def _pipe(cols):
    cat = [c for c in cols if c in CATEGORICAL]
    num = [c for c in cols if c not in CATEGORICAL]
    steps = [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num)]
    if cat:
        steps.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first",
                                                                sparse_output=False))]), cat))
    # Same estimator and grid as src/models/classifiers.py (copied so this script does not need xgboost).
    clf = LogisticRegression(solver="saga", max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE)
    grid = {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100], "clf__l1_ratio": [0.0, 0.5, 1.0]}
    return Pipeline([("prep", ColumnTransformer(steps, remainder="drop")), ("clf", clf)]), grid


def feature_set_metrics() -> pd.DataFrame:
    data = pd.read_parquet(DATASET)
    train, test = data[data[SPLIT] == "train"], data[data[SPLIT] == "test"]
    ytr, yte = train[TARGET].astype(int), test[TARGET].astype(int)
    cols, rows = [], []
    for step, desc, groups in STEPS:
        for g in groups:
            cols += FEATURE_GROUPS[g]
        pipe, grid = _pipe(cols)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv_splitter(), n_jobs=-1, refit=True)
        search.fit(train[cols], ytr)
        oof = cross_val_predict(search.best_estimator_, train[cols], ytr, cv=cv_splitter(),
                                method="predict_proba", n_jobs=-1)[:, 1]
        tau = best_accuracy_threshold(ytr, oof)
        p = search.predict_proba(test[cols])[:, 1]
        pred = (p >= tau).astype(int)
        rows.append({"step": step, "description": desc, "n_features": len(cols), "cv_roc_auc": search.best_score_,
                     "threshold": tau, "test_roc_auc": roc_auc_score(yte, p), "accuracy": accuracy_score(yte, pred),
                     "precision": precision_score(yte, pred), "recall": recall_score(yte, pred),
                     "f1": f1_score(yte, pred)})
        print(rows[-1])
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / "exp_feature_set_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(t))
    for col, color, label, dy in [("accuracy", "#3B6FD9", "Accuracy", 10), ("f1", "#E8668F", "F1", -20),
                                  ("test_roc_auc", "#2E9E6A", "ROC-AUC", 10)]:
        ax.plot(x, t[col], marker="o", lw=3, ms=9, color=color, label=label)
        for xi, v in zip(x, t[col]):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=11,
                        color=color, fontweight="bold")
    ax.axhline(0.553, color="grey", ls="--", lw=1.5)
    ax.text(len(t) - 1, 0.56, "baseline accuracy 0.553", ha="right", fontsize=10, color="grey")
    ax.set_xticks(x, [f"{s}\n{n} feat." for s, n in zip(t.step, t.n_features)], fontsize=10)
    ax.set(ylim=(0.5, 0.95), ylabel="Test score (logistic regression)")
    ax.legend(loc="upper left", fontsize=11, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "f35_feature_set_metrics.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return t


if __name__ == "__main__":
    import sys
    print(confusion_matrices().round(3).to_string())
    print(feature_set_metrics().round(3).to_string())
