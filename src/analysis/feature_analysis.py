"""Notebook 03: feature engineering (PCA, k-means, intensity tertiles) and feature selection.

All fitting uses the training set only.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFECV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.analysis.common import BLUE, GREY, ORANGE, load_data, save_fig, save_table, tuned_pipeline
from src.config import CATEGORICAL, FEATURE_GROUPS, FEATURES, NUMERIC, PROCESSED, RANDOM_STATE, SPLIT, TARGET
from src.features.selectors import correlation_filter, l1_selection, mutual_information_ranking
from src.features.transformers import ActivityPhenotypes, IntensityTertiles
from src.models.pipeline import cv_splitter, load_split

REPEATED_CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
ENGINEERED = ["mean_wake_mims", "mims_p50", "mims_p90", "peak_1min_mims", "peak_30min_mims", "intensity_gradient",
              "sedentary_fraction", "sedentary_bouts_30min", "mean_sedentary_bout_min", "sedentary_breaks_per_hour",
              "active_bouts_10min", "peak_hour_sin", "peak_hour_cos", "interdaily_stability",
              "intradaily_variability", "relative_amplitude", "day_to_day_cv_mims", "weekend_minus_weekday_mims"]


def _train():
    d = load_data()
    act = pd.read_parquet(PROCESSED / "activity_candidates.parquet")
    tr = d[d[SPLIT] == "train"]
    return tr, act.loc[tr.index]


# ------------------------------------------------------------- PCA + k-means ----
def pca_profiles() -> pd.DataFrame:
    tr, act = _train()
    P = act.filter(like="profile_h").to_numpy()
    pca = PCA(n_components=10, random_state=RANDOM_STATE).fit(P)
    t = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(10)], "explained_variance_%":
                      pca.explained_variance_ratio_ * 100, "cumulative_%": np.cumsum(pca.explained_variance_ratio_) * 100})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(t.component, t["explained_variance_%"], color=BLUE)
    axes[0].plot(t.component, t["cumulative_%"], "o-", color=ORANGE, label="cumulative")
    axes[0].set(ylabel="% variance explained", title="PCA of the 24-hour activity profile")
    axes[0].legend()
    for i in range(3):
        axes[1].plot(range(24), pca.components_[i], marker="o", ms=3, label=f"PC{i + 1}")
    axes[1].set(xlabel="Hour of day", ylabel="Loading", title="First three components", xticks=range(0, 24, 2))
    axes[1].legend()
    save_fig(fig, "f08_pca_profiles.png")
    return save_table(t.round(2), "fe_pca_explained_variance.csv")


def kmeans_phenotypes() -> pd.DataFrame:
    tr, act = _train()
    P = act.filter(like="profile_h").to_numpy()
    rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(P)
        rows.append({"k": k, "silhouette": silhouette_score(P, km.labels_), "inertia": km.inertia_})
    scan = pd.DataFrame(rows)
    k = int(scan.loc[scan.silhouette.idxmax(), "k"])
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(P)
    order = np.argsort(km.cluster_centers_.mean(axis=1))
    rank = np.empty_like(order); rank[order] = np.arange(k)
    lab = rank[km.labels_]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(scan.k, scan.silhouette, "o-", color=BLUE)
    axes[0].set(xlabel="k", ylabel="Silhouette", title=f"Choosing k (best k = {k})")
    for c in range(k):
        axes[1].plot(range(24), km.cluster_centers_[order[c]], marker="o", ms=3, label=f"phenotype {c} (n={int((lab == c).sum())})")
    axes[1].set(xlabel="Hour of day", ylabel="log10(MIMS + 1)", title="Cluster centres", xticks=range(0, 24, 2))
    axes[1].legend(fontsize=8)
    prev = pd.Series(tr[TARGET].to_numpy()).groupby(lab).mean() * 100
    axes[2].bar([f"phenotype {c}" for c in prev.index], prev.values, color=ORANGE)
    axes[2].set(ylabel="% with MetS", title="MetS prevalence by activity phenotype")
    save_fig(fig, "f09_kmeans_phenotypes.png")
    save_table(scan.round(4), "fe_kmeans_silhouette.csv")
    return pd.DataFrame({"phenotype": prev.index, "n": pd.Series(lab).value_counts().sort_index().values,
                         "MetS_%": prev.values.round(1)})


# -------------------------------------- do the engineered activity features help? ----
def _pipeline_with_activity(clf, extra_numeric, hist, profile):
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))])
    parts = [("num", num, NUMERIC + extra_numeric), ("cat", cat, CATEGORICAL)]
    if hist:
        parts.append(("tert", Pipeline([("t", IntensityTertiles()), ("s", StandardScaler())]), hist))
    if profile:
        parts.append(("pheno", Pipeline([("p", ActivityPhenotypes(n_clusters=3, random_state=RANDOM_STATE)),
                                         ("s", StandardScaler())]), profile))
    return Pipeline([("prep", ColumnTransformer(parts)), ("clf", clf)])


def activity_feature_test(models=("Logistic Regression", "Gradient Boosting")) -> pd.DataFrame:
    """Repeated CV: final features vs final + engineered activity features / tertiles / PCA + k-means."""
    tr, act = _train()
    X = tr[FEATURES].join(act)
    y = tr[TARGET].astype(int)
    hist, prof = list(act.filter(like="hist_").columns), list(act.filter(like="profile_h").columns)
    variants = {f"Final {len(FEATURES)} features": ([], [], []),
                "+ 18 engineered activity features": (ENGINEERED, [], []),
                "+ intensity tertiles": ([], hist, []),
                "+ PCA scores and k-means phenotype": ([], [], prof),
                "+ all of the above": (ENGINEERED, hist, prof)}
    rows = []
    for m in models:
        clf = tuned_pipeline(m).named_steps["clf"]
        for name, (e, h, p) in variants.items():
            s = cross_val_score(_pipeline_with_activity(clf, e, h, p), X, y, cv=REPEATED_CV, scoring="roc_auc",
                                n_jobs=-1)
            rows.append({"model": m, "features": name, "cv_roc_auc": s.mean(), "cv_std": s.std()})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (m, g) in enumerate(t.groupby("model", sort=False)):
        x = np.arange(len(g)) + i * 0.38
        ax.bar(x, g.cv_roc_auc, 0.36, yerr=g.cv_std, label=m, color=[BLUE, ORANGE][i], capsize=3)
    ax.set(xticks=np.arange(len(variants)) + 0.19, ylabel="CV ROC-AUC (5-fold x 3)",
           ylim=(t.cv_roc_auc.min() - 0.02, t.cv_roc_auc.max() + 0.01),
           title="Do extra accelerometer features help? (training set)")
    ax.set_xticklabels(list(variants), rotation=15, ha="right", fontsize=8)
    ax.legend()
    save_fig(fig, "f10_activity_feature_test.png")
    return save_table(t.round(4), "fe_activity_feature_test.csv")


# ------------------------------------------------------------- feature selection ----
def _numeric_train():
    X, _, y, _ = load_split()
    Xn = pd.get_dummies(X, columns=CATEGORICAL, drop_first=True, dtype=float)
    return Xn, y


def correlation_check(threshold: float = 0.9) -> pd.DataFrame:
    X, _ = _numeric_train()
    kept = correlation_filter(X, threshold)
    corr = X.corr().abs()
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(X.columns) for b in X.columns[i + 1:] if corr.loc[a, b] > threshold]
    t = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "abs_r"]).round(3)
    print(f"correlation filter (|r| > {threshold}): {len(kept)} of {X.shape[1]} columns kept")
    return save_table(t, "fs_correlated_pairs.csv")


def mutual_information() -> pd.DataFrame:
    X, y = _numeric_train()
    t = mutual_information_ranking(X, y, RANDOM_STATE)
    top = t.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.feature, top.mi_score, color=BLUE)
    ax.set(xlabel="Mutual information with MetS", title="Mutual information ranking (training set)")
    save_fig(fig, "f11_mutual_information.png")
    return save_table(t.round(4), "fs_mutual_information.csv")


def l1_and_rfe() -> pd.DataFrame:
    X, y = _numeric_train()
    l1 = set(l1_selection(X, y, C=0.05))
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    rfe = RFECV(LogisticRegression(max_iter=2000), step=1, cv=cv_splitter(), scoring="roc_auc", n_jobs=-1).fit(Xs, y)
    t = pd.DataFrame({"feature": X.columns, "kept_by_L1": [c in l1 for c in X.columns],
                      "RFE_rank": rfe.ranking_, "kept_by_RFECV": rfe.support_})
    scores = rfe.cv_results_["mean_test_score"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(scores) + 1), scores, "o-", ms=3, color=BLUE)
    ax.axvline(rfe.n_features_, color=GREY, ls="--", label=f"best: {rfe.n_features_} columns")
    ax.set(xlabel="Number of columns kept", ylabel="CV ROC-AUC", title="Recursive feature elimination (RFECV, LR)")
    ax.legend()
    save_fig(fig, "f12_rfecv.png")
    print(f"L1 keeps {len(l1)} of {X.shape[1]} columns; RFECV keeps {rfe.n_features_}")
    return save_table(t.sort_values("RFE_rank"), "fs_l1_rfe.csv")


def group_ablation(model: str = "Logistic Regression") -> pd.DataFrame:
    """Repeated CV ROC-AUC lost when one feature group is removed (training set)."""
    X, _, y, _ = load_split()
    full = cross_val_score(tuned_pipeline(model), X, y, cv=REPEATED_CV, scoring="roc_auc", n_jobs=-1).mean()
    rows = []
    for g, cols in FEATURE_GROUPS.items():
        pipe = tuned_pipeline(model)
        ct = pipe.named_steps["prep"]
        ct.transformers = [(n, t, [c for c in c_ if c not in cols]) for n, t, c_ in ct.transformers]
        s = cross_val_score(pipe, X, y, cv=REPEATED_CV, scoring="roc_auc", n_jobs=-1).mean()
        rows.append({"group_removed": g, "n_columns": len(cols), "cv_roc_auc": s, "auc_lost": full - s})
    t = pd.DataFrame(rows).sort_values("auc_lost", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(t.group_removed[::-1], t.auc_lost[::-1], color=ORANGE)
    ax.set(xlabel=f"CV ROC-AUC lost (full model = {full:.3f})", title=f"Feature-group ablation ({model})")
    save_fig(fig, "f13_group_ablation.png")
    return save_table(t.round(4), "fs_group_ablation.csv")
