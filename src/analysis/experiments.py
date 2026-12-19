"""Notebooks 04-06: model-behaviour checks and experiments.

  repeated_cv          spread of CV ROC-AUC per model (5-fold x 10)
  validation_curves    one hyperparameter swept per model
  learning_curves      performance vs training-set size
  class_imbalance      none vs class weights vs SMOTE (inside CV folds)
  survey_weights       NHANES fasting-subsample weights in training and/or evaluation
  cross_cycle          train on one NHANES cycle, test on the other
  threshold_effect     0.5 vs F1-optimal vs accuracy-optimal threshold (test set)
  error_analysis       who the best model misses (test set)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, cross_validate, learning_curve,
                                     validation_curve)

from src.analysis.common import BLUE, GREY, ORANGE, load_data, save_fig, save_table, tuned_pipeline
from src.config import FEATURES, PROCESSED, RANDOM_STATE, SPLIT, TARGET
from src.evaluation.metrics import classification_metrics
from src.models.classifiers import MODEL_NAMES, MODELS, SHORT
from src.models.pipeline import build_pipeline, cv_splitter, load_split, with_probabilities

COLORS = dict(zip(MODEL_NAMES, ["#2a6fdb", "#7aa6f0", "#8c564b", "#9467bd", "#bcbd22", "#2ca02c", "#d62728",
                                "#7f7f7f", "#ff7f0e"]))
SWEEPS = {
    "Logistic Regression": ("clf__C", [0.001, 0.01, 0.1, 1, 10, 100], True),
    "Linear Discriminant Analysis": ("clf__shrinkage", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9], False),
    "k-Nearest Neighbours": ("clf__n_neighbors", [1, 5, 11, 21, 51, 101, 151], False),
    "Support Vector Machine": ("clf__C", [0.01, 0.1, 1, 10, 100], True),
    "Decision Tree": ("clf__max_depth", [1, 2, 3, 4, 6, 8, 12, 16, 20], False),
    "Random Forest": ("clf__min_samples_leaf", [1, 2, 5, 10, 20, 50], False),
    "Gradient Boosting": ("clf__n_estimators", [25, 50, 100, 200, 300, 500], False),
    "Gaussian Naive Bayes": ("clf__var_smoothing", [1e-9, 1e-7, 1e-5, 1e-3, 1e-1], True),
    "XGBoost": ("clf__max_depth", [1, 2, 3, 4, 6, 8], False),
}


def repeated_cv(n_repeats: int = 10) -> pd.DataFrame:
    X, _, y, _ = load_split()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=RANDOM_STATE)
    scores = {}
    for m in MODEL_NAMES:
        r = cross_validate(tuned_pipeline(m), X, y, cv=cv, scoring=["roc_auc", "accuracy"], n_jobs=-1)
        scores[m] = r
    t = pd.DataFrame([{"model": m, "roc_auc_mean": r["test_roc_auc"].mean(), "roc_auc_sd": r["test_roc_auc"].std(),
                       "accuracy_0.5_mean": r["test_accuracy"].mean(), "accuracy_0.5_sd": r["test_accuracy"].std()}
                      for m, r in scores.items()]).sort_values("roc_auc_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    order = list(t.model)
    bp = ax.boxplot([scores[m]["test_roc_auc"] for m in order], tick_labels=[SHORT[m] for m in order],
                    patch_artist=True)
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(COLORS[m]); patch.set_alpha(0.6)
    ax.set(ylabel="ROC-AUC per fold", title=f"Repeated cross-validation (5-fold x {n_repeats}, training set)")
    save_fig(fig, "f14_repeated_cv.png")
    return save_table(t.round(4), "exp_repeated_cv.csv")


def validation_curves() -> pd.DataFrame:
    X, _, y, _ = load_split()
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    rows = []
    for ax, m in zip(axes.ravel(), MODEL_NAMES):
        param, values, log_x = SWEEPS[m]
        pipe = tuned_pipeline(m)
        tr, va = validation_curve(pipe, X, y, param_name=param, param_range=values, cv=cv_splitter(),
                                  scoring="roc_auc", n_jobs=-1)
        x = np.arange(len(values))
        ax.plot(x, tr.mean(1), "o-", color=GREY, label="train")
        ax.plot(x, va.mean(1), "o-", color=COLORS[m], label="validation")
        ax.fill_between(x, va.mean(1) - va.std(1), va.mean(1) + va.std(1), color=COLORS[m], alpha=0.2)
        ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in values], fontsize=7, rotation=30)
        ax.set(title=f"{SHORT[m]}: {param.replace('clf__', '')}", ylabel="ROC-AUC", ylim=(0.75, 1.01))
        ax.legend(fontsize=7)
        rows += [{"model": m, "param": param, "value": v, "train_auc": a, "val_auc": b}
                 for v, a, b in zip(values, tr.mean(1), va.mean(1))]
    fig.suptitle("Validation curves (one hyperparameter at a time, others at tuned values)")
    fig.tight_layout()
    save_fig(fig, "f15_validation_curves.png")
    return save_table(pd.DataFrame(rows).round(4), "exp_validation_curves.csv")


def learning_curves(models=("Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost",
                            "k-Nearest Neighbours", "Decision Tree", "Gaussian Naive Bayes")) -> pd.DataFrame:
    X, _, y, _ = load_split()
    sizes = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rows = []
    for m in models:
        n, tr, va = learning_curve(tuned_pipeline(m), X, y, train_sizes=sizes, cv=cv_splitter(), scoring="roc_auc",
                                   n_jobs=-1, shuffle=True, random_state=RANDOM_STATE)
        ax.plot(n, va.mean(1), "o-", color=COLORS[m], label=SHORT[m])
        rows += [{"model": m, "n_train": int(k), "train_auc": a, "val_auc": b} for k, a, b in zip(n, tr.mean(1), va.mean(1))]
    ax.set(xlabel="Training participants", ylabel="Validation ROC-AUC", title="Learning curves")
    ax.legend(fontsize=8)
    save_fig(fig, "f16_learning_curves.png")
    return save_table(pd.DataFrame(rows).round(4), "exp_learning_curves.csv")


def class_imbalance() -> pd.DataFrame:
    X, _, y, _ = load_split()
    scoring = ["roc_auc", "recall", "precision", "f1", "balanced_accuracy"]
    rows = []
    for m in MODEL_NAMES:
        base = tuned_pipeline(m)
        has_cw = "class_weight" in base.named_steps["clf"].get_params()
        variants = {"None": tuned_pipeline(m, **({"class_weight": None} if has_cw else {}))}
        if has_cw:
            variants["Class weights"] = base
        nw = tuned_pipeline(m, **({"class_weight": None} if has_cw else {}))
        variants["SMOTE"] = ImbPipeline([("prep", nw.named_steps["prep"]), ("smote", SMOTE(random_state=RANDOM_STATE)),
                                         ("clf", nw.named_steps["clf"])])
        for name, pipe in variants.items():
            r = cross_validate(pipe, X, y, cv=cv_splitter(), scoring=scoring, n_jobs=-1)
            rows.append({"model": m, "strategy": name, **{k: r[f"test_{k}"].mean() for k in scoring}})
    return save_table(pd.DataFrame(rows).round(4), "exp_class_imbalance.csv")


def _scores(y, p, w=None) -> dict:
    return {"roc_auc": roc_auc_score(y, p, sample_weight=w), "pr_auc": average_precision_score(y, p, sample_weight=w),
            "brier": brier_score_loss(y, p, sample_weight=w)}


def survey_weights() -> pd.DataFrame:
    d = load_data()
    X, Xt, y, yt = load_split(d)
    w = d.WTSAF2YR / d.WTSAF2YR.mean()
    rows = []
    for m in MODEL_NAMES:
        if m in ("Linear Discriminant Analysis", "k-Nearest Neighbours"):
            continue                                       # no sample_weight support
        for training, fit_kw in [("unweighted", {}), ("survey-weighted", {"clf__sample_weight": w[X.index].to_numpy()})]:
            p = with_probabilities(tuned_pipeline(m)).fit(X, y, **fit_kw).predict_proba(Xt)[:, 1]
            for evaluation, we in [("unweighted", None), ("survey-weighted", w[Xt.index].to_numpy())]:
                rows.append({"model": m, "training": training, "test_evaluation": evaluation, **_scores(yt, p, we)})
    return save_table(pd.DataFrame(rows).round(4), "exp_survey_weights.csv")


def cross_cycle() -> pd.DataFrame:
    d = load_data()
    y_all = d[TARGET].astype(int)
    rows = []
    for m in MODEL_NAMES:
        clf, grid = MODELS[m]
        for a, b in [("2011-2012", "2013-2014"), ("2013-2014", "2011-2012")]:
            tr, te = d.survey_cycle == a, d.survey_cycle == b
            s = GridSearchCV(build_pipeline(clf), grid, scoring="roc_auc", cv=cv_splitter(), n_jobs=-1).fit(
                d.loc[tr, FEATURES], y_all[tr])
            p = with_probabilities(s.best_estimator_).fit(d.loc[tr, FEATURES], y_all[tr]).predict_proba(d.loc[te, FEATURES])[:, 1]
            rows.append({"model": m, "direction": f"{a} -> {b}", "n_train": int(tr.sum()), "n_test": int(te.sum()),
                         "cv_auc_train_cycle": s.best_score_, **_scores(y_all[te], p)})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (direction, g) in enumerate(t.groupby("direction")):
        ax.bar(np.arange(len(g)) + i * 0.4, g.roc_auc, 0.38, label=direction, color=[BLUE, ORANGE][i])
    ax.set(xticks=np.arange(len(MODEL_NAMES)) + 0.2, xticklabels=[SHORT[m] for m in MODEL_NAMES], ylabel="ROC-AUC",
           ylim=(0.8, 1.0), title="Cross-cycle validation (train on one NHANES cycle, test on the other)")
    ax.legend()
    save_fig(fig, "f17_cross_cycle.png")
    return save_table(t.round(4), "exp_cross_cycle.csv")


def threshold_effect() -> pd.DataFrame:
    cv = pd.read_parquet(PROCESSED / "cv_results.parquet").set_index("model")
    test = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    rows = []
    for m in MODEL_NAMES:
        g = test[test.model == m]
        for kind, t in [("0.5", 0.5), ("F1-optimal", cv.loc[m, "threshold_f1"]),
                        ("accuracy-optimal", cv.loc[m, "threshold_accuracy"])]:
            rows.append({"model": m, "threshold_type": kind, "threshold": t,
                         **classification_metrics(g.y_true, g.y_proba, t)})
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, metric in zip(axes, ["accuracy", "recall"]):
        p = t.pivot(index="model", columns="threshold_type", values=metric).loc[MODEL_NAMES]
        x = np.arange(len(p))
        for i, (col, c) in enumerate(zip(["0.5", "F1-optimal", "accuracy-optimal"], [GREY, ORANGE, BLUE])):
            ax.bar(x + (i - 1) * 0.27, p[col], 0.26, label=col, color=c)
        ax.set(xticks=x, xticklabels=[SHORT[m] for m in p.index], ylabel=metric.capitalize(),
               ylim=(0.5, 1.0), title=f"Test {metric} by threshold rule")
        ax.legend(fontsize=8)
    save_fig(fig, "f18_threshold_effect.png")
    return save_table(t.round(4), "exp_threshold_effect.csv")


def error_analysis(model: str | None = None) -> pd.DataFrame:
    d = load_data()
    cv = pd.read_parquet(PROCESSED / "cv_results.parquet").set_index("model")
    model = model or cv.loc[MODEL_NAMES].cv_roc_auc.idxmax()
    tau = cv.loc[model, "threshold_accuracy"]
    test = pd.read_parquet(PROCESSED / "test_predictions.parquet").query("model == @model").set_index("SEQN")
    t = test.join(d[FEATURES])
    t["y_pred"] = (t.y_proba >= tau).astype(int)
    t["age_group"] = pd.cut(t.age, [19, 39, 59, 120], labels=["20-39", "40-59", "60+"]).astype(str)
    t["sex"] = t.female.map({0: "male", 1: "female"})
    t["on_bp_medication"] = t.on_bp_medication.map({1: "on BP medication", 0: "no BP medication"})
    rows = []
    for by in ["age_group", "sex", "race", "on_bp_medication"]:
        for level, s in t.groupby(by):
            pos, neg = s[s.y_true == 1], s[s.y_true == 0]
            rows.append({"group": by, "level": level, "n": len(s), "n_mets": len(pos),
                         "accuracy": (s.y_pred == s.y_true).mean(), "miss_rate": (pos.y_pred == 0).mean() if len(pos) else np.nan,
                         "false_alarm_rate": (neg.y_pred == 1).mean() if len(neg) else np.nan})
    g = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sub = g[g.group.isin(["age_group", "sex", "on_bp_medication"])]
    axes[0].bar(sub.level, sub.miss_rate * 100, color=ORANGE)
    axes[0].set(ylabel="% of MetS cases missed", title=f"Miss rate by group ({SHORT[model]}, test set)")
    axes[0].tick_params(axis="x", rotation=20)
    fn = t[(t.y_true == 1) & (t.y_pred == 0)]
    axes[1].hist(fn.y_proba, bins=np.arange(0, tau + 0.05, 0.05), color=ORANGE)
    axes[1].axvline(tau, color=GREY, ls="--", label=f"threshold {tau:.2f}")
    axes[1].set(xlabel="Predicted risk", ylabel="Missed MetS cases", title="How close were the misses?")
    axes[1].legend()
    save_fig(fig, "f19_error_analysis.png")
    return save_table(g.round(4), "exp_error_analysis.csv")


def feature_set_history() -> pd.DataFrame:
    """How ROC-AUC grew from Set 0 to the final 27 features (LR and GB, training CV and test).

    Earlier rows come from reports/tables/feature_set_history_earlier.csv (results of the earlier
    project versions, kept as a record); the final row is read from this run.
    """
    from src.config import TABLES
    earlier = pd.read_csv(TABLES / "feature_set_history_earlier.csv")
    cv = pd.read_parquet(PROCESSED / "cv_results.parquet").set_index("model")
    test = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    auc = test.groupby("model").apply(lambda g: roc_auc_score(g.y_true, g.y_proba))
    final = {"step": f"Final {len(FEATURES)} features", "description": "watch + questionnaire + blood pressure",
             "lr_cv_auc": cv.loc["Logistic Regression", "cv_roc_auc"], "lr_test_auc": auc["Logistic Regression"],
             "gb_cv_auc": cv.loc["Gradient Boosting", "cv_roc_auc"], "gb_test_auc": auc["Gradient Boosting"],
             "source": "this run"}
    t = pd.concat([earlier.iloc[:-1], pd.DataFrame([final]), earlier.iloc[-1:]], ignore_index=True)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t.lr_test_auc, 0.38, color=BLUE, label="Logistic Regression")
    ax.bar(x + 0.2, t.gb_test_auc, 0.38, color=ORANGE, label="Gradient Boosting")
    final_i = len(t) - 2
    ax.axvspan(final_i - 0.5, final_i + 0.5, color="#2ca02c", alpha=0.12, label="final model")
    ax.axvspan(len(t) - 1.5, len(t) - 0.5, color=GREY, alpha=0.15, label="not used (label leakage)")
    ax.set_xticks(x, t.step, rotation=20, ha="right", fontsize=8)
    ax.set(ylim=(0.7, 0.96), ylabel="Test ROC-AUC", title="From demographics to the final feature set")
    ax.legend(fontsize=8, loc="upper left")
    save_fig(fig, "f28_feature_set_history.png")
    return save_table(t.round(4), "feature_set_history.csv")
