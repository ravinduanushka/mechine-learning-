"""Figures for the final evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from src.models.classifiers import SHORT

COLORS = dict(zip(["Logistic Regression", "Linear Discriminant Analysis", "k-Nearest Neighbours",
                   "Support Vector Machine", "Decision Tree", "Random Forest", "Gradient Boosting",
                   "Gaussian Naive Bayes", "XGBoost"],
                  ["#2a6fdb", "#7aa6f0", "#8c564b", "#9467bd", "#bcbd22", "#2ca02c", "#d62728", "#7f7f7f",
                   "#ff7f0e"]))


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def roc_pr(preds: pd.DataFrame, models) -> plt.Figure:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    prev = preds.y_true.mean()
    for m in models:
        g = preds[preds.model == m]
        fpr, tpr, _ = roc_curve(g.y_true, g.y_proba)
        a.plot(fpr, tpr, color=COLORS.get(m), label=f"{SHORT[m]} ({roc_auc_score(g.y_true, g.y_proba):.3f})")
        p, r, _ = precision_recall_curve(g.y_true, g.y_proba)
        b.plot(r, p, color=COLORS.get(m), label=SHORT[m])
    a.plot([0, 1], [0, 1], "k--", lw=0.8)
    b.axhline(prev, color="k", ls="--", lw=0.8, label=f"prevalence {prev:.2f}")
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    b.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
    a.legend(fontsize=8, title="ROC-AUC"); b.legend(fontsize=8)
    return fig


def confusion(y_true, y_proba, threshold: float, title: str) -> plt.Figure:
    cm = confusion_matrix(y_true, (np.asarray(y_proba) >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm.sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No MetS", "MetS"], yticklabels=["No MetS", "MetS"],
           xlabel="Predicted", ylabel="Actual", title=f"{title}\nthreshold = {threshold:.3f}")
    return fig


def calibration(preds: pd.DataFrame, models) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m in models:
        g = preds[preds.model == m]
        frac, mean = calibration_curve(g.y_true, g.y_proba, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, "o-", ms=3, color=COLORS.get(m), label=SHORT[m])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="Predicted probability", ylabel="Observed fraction with MetS", title="Calibration (test set)")
    ax.legend(fontsize=8)
    return fig


def metric_bars(table: pd.DataFrame, metric: str, label: str) -> plt.Figure:
    t = table[table.metric == metric].sort_values("estimate")
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(t))
    ax.barh(y, t.estimate, color=[COLORS.get(m, "#cccccc") for m in t.model])
    ax.errorbar(t.estimate, y, xerr=[t.estimate - t.ci_low, t.ci_high - t.estimate], fmt="none", color="k", lw=1)
    for yi, v, hi in zip(y, t.estimate, t.ci_high):
        ax.text(hi + 0.005, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set(yticks=y, yticklabels=[SHORT[m] for m in t.model], xlabel=f"{label} (95% bootstrap CI)",
           xlim=(max(0, t.ci_low.min() - 0.05), 1.0), title=f"Test-set {label}")
    return fig


def importance(series: pd.Series, title: str, xlabel: str, top: int = 20) -> plt.Figure:
    s = series.sort_values(key=np.abs).tail(top)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(s) + 1))
    ax.barh(s.index, s.values, color=np.where(s.values >= 0, "#d62728", "#2a6fdb"))
    ax.set(title=title, xlabel=xlabel)
    return fig


def overfitting(cv: pd.DataFrame, test_auc: pd.Series) -> plt.Figure:
    c = cv.set_index("model").loc[test_auc.index]
    x = np.arange(len(c)); w = 0.27
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - w, c.train_roc_auc, w, label="Train (CV folds)", color="#bbbbbb")
    ax.bar(x, c.cv_roc_auc, w, label="Cross-validation", color="#7aa6f0")
    ax.bar(x + w, test_auc.values, w, label="Test", color="#2a6fdb")
    ax.set(xticks=x, xticklabels=[SHORT[m] for m in c.index], ylabel="ROC-AUC", ylim=(0.7, 1.01),
           title="Train vs cross-validation vs test ROC-AUC")
    ax.legend(fontsize=8, ncol=3)
    return fig
