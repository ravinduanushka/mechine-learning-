"""Notebook 02: exploratory data analysis (training set only, so the test set stays unseen)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

from src.analysis.common import BLUE, ORANGE, load_data, save_fig, save_table
from src.config import CATEGORICAL, FEATURE_GROUPS, INTERIM, NUMERIC, PROCESSED, SPLIT, TARGET

LABELS = {0: "No MetS", 1: "MetS"}


def train_rows() -> pd.DataFrame:
    d = load_data()
    return d[d[SPLIT] == "train"]


def class_balance_and_prevalence() -> pd.DataFrame:
    d = train_rows()
    d = d.assign(age_group=pd.cut(d.age, [19, 39, 59, 120], labels=["20-39", "40-59", "60+"]),
                 sex=d.female.map({0: "Male", 1: "Female"}))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    counts = d[TARGET].map(LABELS).value_counts()
    axes[0].bar(counts.index, counts.values, color=[BLUE, ORANGE])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 15, f"{v} ({v / len(d):.0%})", ha="center")
    axes[0].set(title="Class balance (training set)", ylabel="People")
    for ax, by in zip(axes[1:], ["age_group", "sex"]):
        p = d.groupby(by, observed=True)[TARGET].mean() * 100
        ax.bar(p.index.astype(str), p.values, color=BLUE)
        for i, v in enumerate(p.values):
            ax.text(i, v + 1, f"{v:.0f}%", ha="center")
        ax.set(title=f"MetS prevalence by {by.replace('_', ' ')}", ylabel="% with MetS", ylim=(0, 100))
    save_fig(fig, "f02_class_balance_prevalence.png")
    t = d.groupby(["age_group", "sex"], observed=True)[TARGET].agg(["size", "mean"]).round(3)
    return save_table(t.reset_index().rename(columns={"size": "n", "mean": "prevalence"}), "eda_prevalence.csv")


def label_criteria() -> pd.DataFrame:
    """How often each of the five criteria is met, and how they combine (label inputs, never features)."""
    q = pd.read_parquet(INTERIM / "quarantined_clinical_biomarkers.parquet").set_index("SEQN")
    d = train_rows().join(q[["c_waist", "c_trig", "c_hdl", "c_bp", "c_glu", "criteria_sum"]])
    crit = ["c_waist", "c_trig", "c_hdl", "c_bp", "c_glu"]
    t = pd.DataFrame({"criterion": crit, "met_%": [d[c].mean() * 100 for c in crit],
                      "MetS_%_if_met": [d.loc[d[c] == 1, TARGET].mean() * 100 for c in crit]}).round(1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(["Waist", "Trigly.", "HDL", "BP", "Glucose"], t["met_%"], color=BLUE)
    axes[0].set(title="Share meeting each criterion", ylabel="%")
    n = d.criteria_sum.value_counts().sort_index()
    axes[1].bar(n.index.astype(int).astype(str), n.values, color=[BLUE if k < 3 else ORANGE for k in n.index])
    axes[1].set(title="Number of criteria met (orange = MetS)", xlabel="Criteria met", ylabel="People")
    save_fig(fig, "f03_label_criteria.png")
    return save_table(t, "eda_label_criteria.csv")


def numeric_by_class() -> pd.DataFrame:
    """Median by class, Mann-Whitney U test and rank-biserial effect size for every numeric feature."""
    d = train_rows()
    rows = []
    for c in NUMERIC:
        a, b = d.loc[d[TARGET] == 0, c].dropna(), d.loc[d[TARGET] == 1, c].dropna()
        u = mannwhitneyu(b, a)
        rows.append({"feature": c, "median_no_mets": a.median(), "median_mets": b.median(),
                     "effect_rank_biserial": 2 * u.statistic / (len(a) * len(b)) - 1,
                     "p_bonferroni": min(1.0, u.pvalue * len(NUMERIC))})
    t = pd.DataFrame(rows).sort_values("effect_rank_biserial", key=np.abs, ascending=False)
    show = ["age", "waist_cm", "self_reported_bmi", "systolic_bp", "resting_pulse", "total_mims",
            "sleep_wear_min", "diet_sugar_pct"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), show):
        data = [d.loc[d[TARGET] == k, c].dropna() for k in (0, 1)]
        bp = ax.boxplot(data, tick_labels=["No MetS", "MetS"], showfliers=False, patch_artist=True)
        for patch, col in zip(bp["boxes"], [BLUE, ORANGE]):
            patch.set_facecolor(col); patch.set_alpha(0.6)
        ax.set_title(c, fontsize=10)
    fig.suptitle("Numeric features by class (training set, outliers hidden)")
    save_fig(fig, "f04_numeric_by_class.png")
    return save_table(t.round(4), "eda_numeric_by_class.csv")


def binary_and_categorical_by_class() -> pd.DataFrame:
    d = train_rows()
    cols = CATEGORICAL + ["female", "family_diabetes", "family_early_heart", "thinks_overweight", "on_bp_medication",
                          "bp_high_or_treated", "on_cholesterol_medication", "on_diabetes_medication",
                          "self_rated_health"]
    rows = []
    for c in cols:
        tab = pd.crosstab(d[c].fillna(-1), d[TARGET])
        chi2, p, *_ = chi2_contingency(tab)
        for level, r in tab.iterrows():
            rows.append({"feature": c, "level": level, "n": int(r.sum()), "MetS_%": r[1] / r.sum() * 100,
                         "chi2_p": p})
    t = pd.DataFrame(rows).round(4)
    meds = t[t.feature.isin(["on_bp_medication", "on_cholesterol_medication", "on_diabetes_medication",
                             "bp_high_or_treated", "family_diabetes", "thinks_overweight"]) & (t.level == 1)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(meds.feature, meds["MetS_%"], color=ORANGE)
    ax.axvline(d[TARGET].mean() * 100, color="k", ls="--", lw=1, label="overall prevalence")
    ax.set(xlabel="% with MetS among people answering 'yes'", title="MetS prevalence by yes/no feature")
    ax.legend()
    save_fig(fig, "f05_binary_by_class.png")
    return save_table(t, "eda_categorical_by_class.csv")


def correlations() -> pd.DataFrame:
    d = train_rows()[NUMERIC]
    corr = d.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set(xticks=range(len(corr)), yticks=range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7); ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman r")
    ax.set_title("Feature correlations (training set)")
    save_fig(fig, "f06_correlation_heatmap.png")
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().rename("spearman_r").reset_index()
    pairs = pairs.reindex(pairs.spearman_r.abs().sort_values(ascending=False).index).head(15)
    return save_table(pairs.round(3), "eda_top_correlations.csv")


def activity_profile() -> pd.DataFrame:
    """Mean 24-hour activity curve by class (from the wrist accelerometer)."""
    d = train_rows()
    prof = pd.read_parquet(PROCESSED / "activity_candidates.parquet").loc[d.index].filter(like="profile_h")
    m = prof.groupby(d[TARGET]).mean().T
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, col in [(0, BLUE), (1, ORANGE)]:
        ax.plot(range(24), m[k].values, color=col, marker="o", ms=3, label=LABELS[k])
    ax.set(xlabel="Hour of day", ylabel="log10(MIMS + 1), mean", xticks=range(0, 24, 2),
           title="Average 24-hour activity profile (training set)")
    ax.legend()
    save_fig(fig, "f07_activity_profile.png")
    return save_table(m.rename(columns=LABELS).round(4), "eda_activity_profile.csv", index=True)


def feature_overview() -> pd.DataFrame:
    return pd.DataFrame([(g, c) for g, cols in FEATURE_GROUPS.items() for c in cols], columns=["group", "feature"])
