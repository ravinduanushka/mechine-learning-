"""Generic feature-importance and selection-stability helpers.

The v1 helpers that rebuilt pipelines from cv_results_summary were removed:
the end-to-end pipeline saves fitted models in models/tuned_pipelines.joblib
(src/pipeline/train_stage.py) and computes importance in src/pipeline/experiments.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from src.features.selectors import correlation_filter, l1_selection, mutual_information_ranking
from src.models.classifiers import RANDOM_STATE


# --- Feature importance ------------------------------------------------------
def lr_odds_ratios(pipe, feature_names) -> pd.DataFrame:
    """Logistic Regression odds ratio per +1 SD of each feature (OR > 1 raises risk)."""
    coef = pipe.named_steps["clf"].coef_.ravel()
    return (pd.DataFrame({"feature": list(feature_names), "coefficient": coef,
                          "odds_ratio": np.exp(coef)})
            .assign(abs_coef=lambda d: d.coefficient.abs())
            .sort_values("abs_coef", ascending=False, ignore_index=True)
            .drop(columns="abs_coef"))


def tree_importance(pipe, feature_names) -> pd.DataFrame:
    """Gini (impurity) importance of a fitted tree ensemble."""
    imp = pipe.named_steps["clf"].feature_importances_
    return (pd.DataFrame({"feature": list(feature_names), "importance": imp})
            .sort_values("importance", ascending=False, ignore_index=True))


def permutation_importance_auc(pipe, X_test, y_test, n_repeats: int = 20,
                               seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Drop in test ROC-AUC when each column is randomly shuffled."""
    result = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                    n_repeats=n_repeats, random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"feature": X_test.columns,
                          "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
            .sort_values("importance_mean", ascending=False, ignore_index=True))


def rank_table(**importances: pd.Series) -> pd.DataFrame:
    """Rank features under each importance method (1 = top) and add the mean rank."""
    ranks = pd.DataFrame({name: s.abs().rank(ascending=False) for name, s in importances.items()})
    return ranks.assign(mean_rank=ranks.mean(axis=1)).sort_values("mean_rank")


# --- Selection stability -----------------------------------------------------
def selection_stability(X_train: pd.DataFrame, y_train: pd.Series, n_splits: int = 5,
                        mi_top_k: int = 15, l1_C: float = 0.05) -> pd.DataFrame:
    """Share of training folds in which each feature is selected.

    filter_mi:   correlation filter, then top-k mutual information
    embedded_l1: non-zero coefficient in L1 logistic regression
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    counts = {"filter_mi": pd.Series(0.0, index=X_train.columns),
              "embedded_l1": pd.Series(0.0, index=X_train.columns)}

    for fit_idx, _ in cv.split(X_train, y_train):
        X_fold, y_fold = X_train.iloc[fit_idx], y_train.iloc[fit_idx]

        kept = correlation_filter(X_fold, 0.9)
        mi = mutual_information_ranking(X_fold[kept], y_fold, RANDOM_STATE)
        counts["filter_mi"][mi["feature"].head(mi_top_k)] += 1

        counts["embedded_l1"][l1_selection(X_fold, y_fold, C=l1_C)] += 1

    freq = pd.DataFrame(counts) / n_splits
    freq["both_methods"] = freq.min(axis=1)
    return freq.sort_values(["both_methods", "embedded_l1"], ascending=False)
