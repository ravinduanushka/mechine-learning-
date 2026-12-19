"""Extra analyses asked for by the lecturer (stage 5).

  python -m src.pipeline.improvements                    # everything
  python -m src.pipeline.improvements --only errors      # one part

  quality   missing values, duplicates, IQR outliers (and do outliers matter?)
  overfit   train score vs CV score for the 8 tuned models
  curves    validation curves: score vs model complexity (underfit / overfit)
  features  do the new features (Set C) improve on Set B?
  lifestyle do family history, alcohol and diet (Set D) improve on Set B?
  errors    who are the at-risk test people the model missed?

Everything is measured with CV on the TRAINING data. Only the error analysis
(and the test column of "overfit") reads the saved test predictions, and
nothing is tuned on them.
"""

from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, cross_validate, validation_curve  # noqa: E402

from src.evaluation import plots  # noqa: E402
from src.features.feature_sets import (EXTRA_COLS, EXTRA_GROUPS, LIFESTYLE_GROUPS,  # noqa: E402
                                       SET0_NUMERIC, SETA_NUMERIC, SETB_NUMERIC, columns_for)
from src.models.classifiers import MODEL_NAMES, SHORT  # noqa: E402
from src.models.pipeline import PROCESSED, ROOT, cv_splitter, load_dataset, load_split  # noqa: E402
from src.pipeline.experiments import tuned_params, tuned_pipeline  # noqa: E402

TABLES, FIGURES = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
BLUE, ORANGE, GREY = plots.MODEL_COLORS[0], plots.MODEL_COLORS[1], plots.GREY
BEST = "Logistic Regression"


def save(fig, name):
    fig.tight_layout()
    plots.save(fig, FIGURES / name)
    plt.close(fig)


# ------------------------------------------------------ 1. data quality ----
class IQRClipper(BaseEstimator, TransformerMixin):
    """Cap values at Q1 - 1.5 IQR and Q3 + 1.5 IQR; limits are learned from the training fold only."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        self.low_, self.high_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return pd.DataFrame(X).clip(self.low_, self.high_, axis=1)

    def get_feature_names_out(self, names=None):
        return np.asarray(self.low_.index if names is None else names)


def quality():
    data = load_dataset()
    numeric = SET0_NUMERIC + SETA_NUMERIC + SETB_NUMERIC + EXTRA_COLS
    used = numeric + ["female", "race", "education", "smoking_status"]

    missing = pd.DataFrame({"n_missing": data[used].isna().sum(), "percent": data[used].isna().mean() * 100})
    missing = missing[missing.n_missing > 0].sort_values("n_missing", ascending=False).round(2)
    missing.to_csv(TABLES / "q1_missing_values.csv", index_label="feature")

    dup = pd.DataFrame([
        {"check": "same participant ID (SEQN) twice", "n": int(data.index.duplicated().sum())},
        {"check": "identical full rows", "n": int(data.duplicated().sum())},
        {"check": "identical activity features", "n": int(data[SETA_NUMERIC + SETB_NUMERIC].duplicated().sum())},
        {"check": "participant in both train and test",
         "n": len(set(data.index[data.split == "train"]) & set(data.index[data.split == "test"]))},
    ])
    dup.to_csv(TABLES / "q2_duplicates.csv", index=False)

    numeric = [c for c in numeric if c not in EXTRA_GROUPS["Age interactions"]]     # products of other columns
    clip = IQRClipper().fit(data[numeric])
    low, high = data[numeric] < clip.low_, data[numeric] > clip.high_
    out = pd.DataFrame({"lower_limit": clip.low_, "upper_limit": clip.high_, "n_low": low.sum(), "n_high": high.sum(),
                        "min": data[numeric].min(), "max": data[numeric].max()})
    out["n_outliers"] = out.n_low + out.n_high
    out["percent"] = out.n_outliers / len(data) * 100
    out = out.sort_values("n_outliers", ascending=False).round(3)
    out.to_csv(TABLES / "q3_outliers_iqr.csv", index_label="feature")

    # Do the outliers change the model? Same folds, with and without capping.
    X, _, y, _ = load_split("Set B", data)
    rows = []
    for name in [BEST, "Random Forest"]:
        for label, cap in [("outliers kept", False), ("outliers capped (IQR)", True)]:
            pipe = tuned_pipeline(name, tuned_params()[name])
            if cap:
                num = dict((n, t) for n, t, _ in pipe.named_steps["prep"].transformers)["num"]
                num.steps.insert(1, ("clip", IQRClipper()))
            s = cross_val_score(pipe, X, y, cv=cv_splitter(), scoring="roc_auc", n_jobs=-1)
            rows.append({"model": name, "data": label, "cv_roc_auc": s.mean(), "cv_std": s.std()})
    effect = pd.DataFrame(rows).round(4)
    effect.to_csv(TABLES / "q4_outlier_effect.csv", index=False)

    top = out.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.percent, color=BLUE)
    for i, (p, n) in enumerate(zip(top.percent, top.n_outliers)):
        ax.text(p + 0.1, i, f"{int(n)}", va="center", fontsize=8)
    ax.set(xlabel="% of participants outside the IQR limits (label = count)",
           title=f"IQR outlier check, 15 most affected features (n = {len(data):,})")
    save(fig, "f12_outliers_iqr.png")
    for t in (missing, dup, out.head(10), effect):
        print(t.to_string(), "\n")


# ---------------------------------------------------- 2. overfitting check ----
def overfit():
    X, _, y, _ = load_split("Set B")
    test = pd.read_csv(TABLES / "test_roc_auc_by_feature_set.csv", index_col=0)["Set B"]
    rows = []
    for m in MODEL_NAMES:
        r = cross_validate(tuned_pipeline(m, tuned_params()[m]), X, y, cv=cv_splitter(), scoring="roc_auc",
                           return_train_score=True, n_jobs=-1)
        rows.append({"model": m, "train_auc": r["train_score"].mean(), "cv_auc": r["test_score"].mean(),
                     "cv_std": r["test_score"].std(), "gap": r["train_score"].mean() - r["test_score"].mean(),
                     "test_auc": test[m]})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows).sort_values("gap")
    t["verdict"] = np.select([t.gap < 0.03, t.gap < 0.10], ["good fit", "mild overfitting"], "strong overfitting")
    t.round(4).to_csv(TABLES / "e7_overfitting_check.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    i = np.arange(len(t))
    ax.bar(i - 0.2, t.train_auc, 0.38, color=ORANGE, label="Train")
    ax.bar(i + 0.2, t.cv_auc, 0.38, yerr=t.cv_std, capsize=2, color=BLUE, label="5-fold CV (± SD)")
    for k, r in enumerate(t.itertuples()):
        ax.text(k, max(r.train_auc, r.cv_auc + r.cv_std) + 0.012, f"gap {r.gap:.3f}", ha="center", fontsize=8)
    ax.set_xticks(i, [SHORT[m] for m in t.model])
    ax.set(ylim=(0.5, 1.08), ylabel="ROC-AUC", title="E7  Overfitting check: train vs CV score (Set B, tuned models)")
    ax.legend(loc="upper left", ncol=2)
    save(fig, "f13_overfitting_check.png")
    print(t.round(3).to_string(index=False))


# ------------------------------------------------- 3. validation curves ----
CURVES = [  # model, parameter, values, axis label, log scale
    (BEST, "C", np.logspace(-3, 3, 10), "C  (small = strong regularisation)", True),
    ("Support Vector Machine", "C", np.logspace(-2, 5, 8), "C  (RBF kernel, gamma = 0.001)", True),
    ("Decision Tree", "max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 14, 20], "max_depth  (min_samples_leaf = 1)", False),
]


def curves():
    X, _, y, _ = load_split("Set B")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    rows = []
    for ax, (m, par, values, label, log) in zip(axes, CURVES):
        params = dict(tuned_params()[m])
        chosen = params[par]
        if m == "Decision Tree":
            params["min_samples_leaf"] = 1          # show the pure effect of depth
        tr, cv = validation_curve(tuned_pipeline(m, params), X, y, param_name=f"clf__{par}", param_range=values,
                                  cv=cv_splitter(), scoring="roc_auc", n_jobs=-1)
        rows += [{"model": m, "parameter": par, "value": v, "train_auc": a, "cv_auc": b, "cv_std": s}
                 for v, a, b, s in zip(values, tr.mean(1), cv.mean(1), cv.std(1))]
        ax.plot(values, tr.mean(1), "o-", ms=4, color=ORANGE, label="Train")
        ax.plot(values, cv.mean(1), "o-", ms=4, color=BLUE, label="5-fold CV")
        ax.fill_between(values, cv.mean(1) - cv.std(1), cv.mean(1) + cv.std(1), color=BLUE, alpha=0.15, lw=0)
        ax.axvline(chosen, ls="--", lw=1, color=GREY, label=f"chosen: {chosen}")
        if log:
            ax.set_xscale("log")
        ax.set(title=m, xlabel=label, ylim=(0.48, 1.02))
        ax.legend(loc="center right" if m == "Decision Tree" else "upper left", fontsize=8)
    axes[2].set_xticks([1, 4, 8, 12, 16, 20])
    axes[0].set_ylabel("ROC-AUC")
    fig.suptitle("E8  Validation curves (Set B): left = underfitting, widening gap = overfitting", fontweight="bold")
    save(fig, "f14_validation_curves.png")
    t = pd.DataFrame(rows).round(4)
    t.to_csv(TABLES / "e8_validation_curves.csv", index=False)
    print(t.to_string(index=False))


# ------------------------------------------------------ 4. new features ----
def compare_with_set_b(new_set: str, groups: dict, table_file: str, figure_file: str, title: str, repeats: int = 5):
    """New set vs Set B on the same 5 x 5 folds. Hyperparameters stay at the Set B optimum."""
    data = load_dataset()
    new_cols = [c for cols in groups.values() for c in cols]
    X, _, y, _ = load_split(new_set, data)
    rkf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
    correction = 1 / (5 * repeats) + 1 / 4       # Nadeau-Bengio: CV folds share training data
    rows, kept = [], {}

    def score(model, fs, drop=()):
        cols = [c for g in columns_for(fs).values() for c in g if c not in drop]
        pipe = tuned_pipeline(model, tuned_params()[model], feature_set=fs, drop_columns=drop)
        return cross_val_score(pipe, X[cols], y, cv=rkf, scoring="roc_auc", n_jobs=-1)

    def add(table, label, model, new, old):
        d = new - old
        half = 2.064 * np.sqrt(d.var(ddof=1) * correction)          # t(0.975, 24 df)
        rows.append({"comparison": table, "added": label, "model": model, "cv_auc_before": old.mean(),
                     "cv_auc_after": new.mean(), "difference": d.mean(),
                     "ci_low": d.mean() - half, "ci_high": d.mean() + half})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    for m in MODEL_NAMES:
        kept[m] = score(m, "Set B")
        add(f"{new_set} vs Set B", f"all {len(new_cols)} new features", m, score(m, new_set), kept[m])
    for g, cols in groups.items():         # each group alone, logistic regression
        others = [c for c in new_cols if c not in cols]
        add("one group at a time", g, BEST, score(BEST, new_set, drop=others), kept[BEST])
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / table_file, index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    names = [SHORT[r.model] if r.comparison.startswith("Set") else f"LR + {r.added}" for r in t.itertuples()]
    pos = np.arange(len(t))[::-1]
    ax.errorbar(t.difference, pos, xerr=[t.difference - t.ci_low, t.ci_high - t.difference], fmt="o",
                color=BLUE, capsize=3, lw=1.5)
    ax.axvline(0, color=GREY, ls="--", lw=1)
    ax.axhline(len(groups) - 0.5, color=GREY, lw=0.6)
    ax.set_yticks(pos, names)
    ax.set(xlabel="Change in CV ROC-AUC against Set B (95 % CI)",
           title=f"{title} (above line: all {len(new_cols)}; below: one group)")
    save(fig, figure_file)


def features():
    compare_with_set_b("Set C", EXTRA_GROUPS, "e9_new_features.csv", "f15_new_features.png",
                       "E9  Effect of the new features")


def lifestyle():
    if not (PROCESSED / "lifestyle_features.parquet").exists():
        print("Skipped: first run  python -m src.features.lifestyle_features")
        return
    compare_with_set_b("Set D", LIFESTYLE_GROUPS, "e11_lifestyle_features.csv", "f17_lifestyle_features.png",
                       "E11  Family history, alcohol, diet")


# ---------------------------------------------------- 5. error analysis ----
PROFILE = ["age", "income_poverty_ratio", "total_mims", "mean_wake_mims", "peak_1min_mims", "peak_30min_mims",
           "sedentary_fraction", "mean_sedentary_bout_min", "sedentary_breaks_per_hour", "wake_wear_min",
           "sleep_wear_min"]


def _outcomes(file: str, data: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_parquet(PROCESSED / file)
    p = p[(p.feature_set == "Set B") & (p.model == BEST)].set_index("SEQN")
    d = data.join(p[["y_true", "y_proba", "y_pred"]], how="inner")
    d["outcome"] = np.select([(d.y_true == 1) & (d.y_pred == 1), (d.y_true == 1) & (d.y_pred == 0),
                              (d.y_true == 0) & (d.y_pred == 1)],
                             ["caught (TP)", "missed (FN)", "false alarm (FP)"], "correct healthy (TN)")
    return d


def errors():
    data = load_dataset()
    # out-of-fold training predictions give a larger sample to check the same pattern
    test, oof = _outcomes("test_predictions.parquet", data), _outcomes("oof_predictions.parquet", data)
    print(test.outcome.value_counts().to_string(), "\n")

    rows = []
    for c in PROFILE:
        r = {"feature": c}
        for tag, d in [("test", test), ("train_oof", oof)]:
            fn, tp = d.loc[d.outcome == "missed (FN)", c].dropna(), d.loc[d.outcome == "caught (TP)", c].dropna()
            u = mannwhitneyu(fn, tp)
            r |= {f"{tag}_missed_median": fn.median(), f"{tag}_caught_median": tp.median(),
                  f"{tag}_effect": 2 * u.statistic / (len(fn) * len(tp)) - 1,      # rank-biserial, -1 to 1
                  f"{tag}_p_bonferroni": min(1.0, u.pvalue * len(PROFILE))}
        r["healthy_TN_median"] = test.loc[test.outcome == "correct healthy (TN)", c].median()
        rows.append(r)
    prof = pd.DataFrame(rows)
    prof.to_csv(TABLES / "e10_missed_vs_caught.csv", index=False)

    rows = []
    for tag, d in [("test", test), ("train_oof", oof)]:
        d = d.assign(age_group=pd.cut(d.age, [19, 39, 59, 120], labels=["20-39", "40-59", "60+"]).astype(str),
                     sex=d.female.map({0: "male", 1: "female"}))
        for by in ["age_group", "sex", "race"]:
            for g, s in d.groupby(by):
                pos, neg = s[s.y_true == 1], s[s.y_true == 0]
                rows.append({"data": tag, "group": by, "level": g, "n_at_risk": len(pos),
                             "n_missed": int((pos.y_pred == 0).sum()), "miss_rate": (pos.y_pred == 0).mean(),
                             "false_alarm_rate": (neg.y_pred == 1).mean(),
                             "auc_within_group": roc_auc_score(s.y_true, s.y_proba)})
    groups = pd.DataFrame(rows)
    groups.to_csv(TABLES / "e10_miss_rate_by_group.csv", index=False)

    fn = test[test.outcome == "missed (FN)"].sort_values("y_proba", ascending=False)
    fn[["y_proba", "age", "female", "race", "smoking_status"] + PROFILE[2:]].round(3).to_csv(
        TABLES / "e10_missed_people.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for name, col in [("caught (TP)", BLUE), ("missed (FN)", ORANGE)]:
        s = test[test.outcome == name]
        axes[0].scatter(s.age, s.peak_1min_mims, s=16, alpha=0.75, color=col, label=f"{name}, n = {len(s)}")
    axes[0].set(xlabel="Age (years)", ylabel="Peak 1-min activity (MIMS)", title="At-risk test people")
    axes[0].legend()
    g = groups[(groups.data == "test") & groups.group.isin(["age_group", "sex"])]
    axes[1].bar(g.level, g.miss_rate * 100, color=ORANGE)
    for i, r in enumerate(g.itertuples()):
        axes[1].text(i, r.miss_rate * 100 + 0.8, f"{r.n_missed}/{r.n_at_risk}", ha="center", fontsize=8)
    axes[1].set(ylabel="% of at-risk people missed", title="Miss rate by group (test)")
    tau = float(pd.read_csv(TABLES / "e1_cv_results.csv").query("feature_set == 'Set B' and model == @BEST").threshold_f1.iloc[0])
    axes[2].hist(fn.y_proba, bins=np.arange(0, tau + 0.04, 0.04), color=ORANGE)
    axes[2].axvline(tau, color=GREY, ls="--", lw=1, label=f"threshold {tau:.3f}")
    axes[2].set(xlabel="Predicted risk", ylabel="Missed people", title="How close were the misses?")
    axes[2].legend(loc="upper left")
    save(fig, "f16_error_analysis.png")
    print(prof.round(3).T.to_string(), "\n\n", groups.round(3).to_string(index=False))
    print("\nmissed within 0.10 of the threshold:", int((fn.y_proba > tau - 0.10).sum()), "of", len(fn))


PARTS = {"quality": quality, "overfit": overfit, "curves": curves, "features": features,
         "lifestyle": lifestyle, "errors": errors}


def run(only: str | None = None):
    warnings.filterwarnings("ignore")
    for name in [only] if only else PARTS:
        print(f"\n===== {name} =====", flush=True)
        PARTS[name]()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(PARTS))
    run(ap.parse_args().only)
