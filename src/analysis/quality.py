"""Notebook 01: data-quality checks (missing values, duplicates, outliers and their effect)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import cross_val_score

from src.analysis.common import BLUE, load_data, save_fig, save_table, tuned_pipeline
from src.config import CATEGORICAL, FEATURES, NUMERIC, SPLIT
from src.models.pipeline import cv_splitter, load_split

BINARY = [c for c in NUMERIC if c in ("female", "family_diabetes", "family_early_heart", "thinks_overweight",
                                      "on_bp_medication", "bp_high_or_treated", "on_cholesterol_medication",
                                      "on_diabetes_medication", "self_rated_health")]
CONTINUOUS = [c for c in NUMERIC if c not in BINARY]


class IQRClipper(BaseEstimator, TransformerMixin):
    """Cap values outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR]; limits learned on the training fold."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        self.low_, self.high_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        discrete = X.nunique() <= 5                       # yes/no and 1-5 answers are never capped
        self.low_[discrete], self.high_[discrete] = -np.inf, np.inf
        return self

    def transform(self, X):
        return pd.DataFrame(X).clip(self.low_, self.high_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def missing_values(data=None) -> pd.DataFrame:
    data = load_data() if data is None else data
    t = pd.DataFrame({"n_missing": data[FEATURES].isna().sum(), "percent": data[FEATURES].isna().mean() * 100})
    t = t[t.n_missing > 0].sort_values("n_missing", ascending=False).round(2)
    return save_table(t, "q1_missing_values.csv", index=True)


def duplicates(data=None) -> pd.DataFrame:
    data = load_data() if data is None else data
    t = pd.DataFrame([
        {"check": "same participant ID (SEQN) twice", "n": int(data.index.duplicated().sum())},
        {"check": "identical feature rows", "n": int(data[FEATURES].duplicated().sum())},
        {"check": "participant in both train and test",
         "n": len(set(data.index[data[SPLIT] == "train"]) & set(data.index[data[SPLIT] == "test"]))},
    ])
    return save_table(t, "q2_duplicates.csv")


def outliers(data=None) -> pd.DataFrame:
    data = load_data() if data is None else data
    clip = IQRClipper().fit(data[CONTINUOUS])
    low, high = data[CONTINUOUS] < clip.low_, data[CONTINUOUS] > clip.high_
    t = pd.DataFrame({"lower_limit": clip.low_, "upper_limit": clip.high_, "n_low": low.sum(), "n_high": high.sum(),
                      "min": data[CONTINUOUS].min(), "max": data[CONTINUOUS].max()})
    t["n_outliers"] = t.n_low + t.n_high
    t["percent"] = t.n_outliers / len(data) * 100
    t = t.sort_values("n_outliers", ascending=False).round(3)
    top = t.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.percent, color=BLUE)
    for i, (p, n) in enumerate(zip(top.percent, top.n_outliers)):
        ax.text(p + 0.1, i, f"{int(n)}", va="center", fontsize=8)
    ax.set(xlabel="% of participants outside the IQR limits (label = count)", title="IQR outlier check")
    save_fig(fig, "f01_outliers_iqr.png")
    return save_table(t, "q3_outliers_iqr.csv", index=True)


def outlier_effect(models=("Logistic Regression", "Gradient Boosting")) -> pd.DataFrame:
    """Same CV folds with and without IQR capping inside the pipeline."""
    X, _, y, _ = load_split()
    rows = []
    for m in models:
        for label, cap in [("outliers kept", False), ("outliers capped (IQR)", True)]:
            pipe = tuned_pipeline(m)
            if cap:
                num = dict((n, t) for n, t, _ in pipe.named_steps["prep"].transformers)["num"]
                num.steps.insert(1, ("clip", IQRClipper()))
            s = cross_val_score(pipe, X, y, cv=cv_splitter(), scoring="roc_auc", n_jobs=-1)
            rows.append({"model": m, "data": label, "cv_roc_auc": s.mean(), "cv_std": s.std()})
    return save_table(pd.DataFrame(rows).round(4), "q4_outlier_effect.csv")


def categorical_levels(data=None) -> pd.DataFrame:
    data = load_data() if data is None else data
    rows = [{"feature": c, "level": str(k), "n": int(v)} for c in CATEGORICAL
            for k, v in data[c].value_counts(dropna=False).items()]
    return save_table(pd.DataFrame(rows), "q5_categorical_levels.csv")
