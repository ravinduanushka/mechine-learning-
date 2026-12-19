"""Stage 4: test-set evaluation, statistics and figures (proposal 4.8).

Run after train_stage and experiments:  python -m src.pipeline.evaluate_stage
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.evaluation.bootstrap import bootstrap_indices, bootstrap_metrics  # noqa: E402
from src.evaluation.metrics import delong_test  # noqa: E402
from src.evaluation import plots  # noqa: E402
from src.features.feature_sets import ALL_SETS as FEATURE_SETS  # noqa: E402   Set 0 / A / B / C / D / E
from src.models.classifiers import MODEL_NAMES, SHORT  # noqa: E402
from src.models.pipeline import PROCESSED, ROOT  # noqa: E402

TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
BEST_SET = "Set B"


def load_predictions():
    preds = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    summary = pd.read_parquet(PROCESSED / "cv_results_summary.parquet")
    return preds, summary


# ------------------------------------------------------------- metrics ----
def performance_table(preds: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Every metric with a 95% bootstrap CI, at tau = 0.5 and at the F1-optimal tau."""
    tau = summary.set_index(["feature_set", "model"]).threshold_f1
    rows = []
    for (fs, m), g in preds.groupby(["feature_set", "model"], sort=False):
        taus = {"0.5": 0.5}
        if (fs, m) in tau.index:
            taus["F1-optimal"] = float(tau[(fs, m)])
        for kind, t in taus.items():
            b = bootstrap_metrics(g.y_true.to_numpy(), g.y_proba.to_numpy(), threshold=t)
            for metric, r in b.iterrows():
                rows.append({"feature_set": fs, "model": m, "threshold_type": kind, "threshold": t,
                             "metric": metric, **r.to_dict()})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "model_performance_metrics.csv", index=False)
    return out


def headline_table(perf: pd.DataFrame, feature_set: str = BEST_SET) -> pd.DataFrame:
    """One row per model: ROC/PR-AUC, Brier (threshold-free) + F1-optimal threshold metrics."""
    p = perf[perf.feature_set == feature_set]
    free = p[p.threshold_type == "0.5"].pivot(index="model", columns="metric", values="estimate")
    f1 = p[p.threshold_type == "F1-optimal"].pivot(index="model", columns="metric", values="estimate")
    ci = p[(p.threshold_type == "0.5") & (p.metric == "roc_auc")].set_index("model")
    t = pd.DataFrame({
        "ROC-AUC": free.roc_auc, "ROC-AUC 95% CI": ci.apply(lambda r: f"[{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1),
        "PR-AUC": free.pr_auc, "Brier": free.brier,
        "Accuracy": f1.accuracy, "Precision": f1.precision, "Recall": f1.recall, "F1": f1.f1,
        "Balanced acc.": f1.balanced_accuracy,
    })
    order = [m for m in MODEL_NAMES if m in t.index] + (["Majority class"] if "Majority class" in t.index else [])
    t = t.loc[order].sort_values("ROC-AUC", ascending=False)
    t.to_csv(TABLES / f"headline_results_{feature_set.replace(' ', '_')}.csv")
    return t


def auc_by_set(preds: pd.DataFrame) -> pd.DataFrame:
    t = (preds[preds.model != "Majority class"].groupby(["model", "feature_set"])
         .apply(lambda g: roc_auc_score(g.y_true, g.y_proba)).unstack()[FEATURE_SETS])
    t = t.loc[[m for m in MODEL_NAMES if m in t.index]]
    t.to_csv(TABLES / "test_roc_auc_by_feature_set.csv")
    return t


# ---------------------------------------------------------- statistics ----
def _paired_auc_diff(y, a, b, n_boot=1000):
    diffs = [roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]) for i in bootstrap_indices(y, n_boot)]
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def statistical_tests(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    wide = preds.pivot_table(index=["feature_set", "SEQN"], columns="model", values="y_proba")
    ytrue = preds.drop_duplicates(["feature_set", "SEQN"]).set_index(["feature_set", "SEQN"]).y_true
    # (1) feature-set comparisons within each model
    for m in MODEL_NAMES:
        for a, b in [("Set 0", "Set A"), ("Set A", "Set B"), ("Set 0", "Set B"),
                     ("Set B", "Set C"), ("Set B", "Set D"), ("Set 0", "Set D"),
                     ("Set D", "Set E"), ("Set B", "Set E")]:
            pa, pb = wide.loc[a][m], wide.loc[b][m]
            idx = pa.index.intersection(pb.index)
            y = ytrue.loc[a].loc[idx].to_numpy()
            d = delong_test(y, pa.loc[idx].to_numpy(), pb.loc[idx].to_numpy())
            lo, hi = _paired_auc_diff(y, pa.loc[idx].to_numpy(), pb.loc[idx].to_numpy())
            rows.append({"comparison": "feature sets", "model": m, "a": a, "b": b,
                         "auc_a": d["auc_a"], "auc_b": d["auc_b"], "diff_b_minus_a": -d["auc_diff"],
                         "diff_ci_low": lo, "diff_ci_high": hi, "delong_p": d["p_value"]})
    # (2) model comparisons on Set B: best model vs every other
    b = wide.loc[BEST_SET]
    y = ytrue.loc[BEST_SET].loc[b.index].to_numpy()
    aucs = {m: roc_auc_score(y, b[m]) for m in MODEL_NAMES}
    best = max(aucs, key=aucs.get)
    for m in MODEL_NAMES:
        if m == best:
            continue
        d = delong_test(y, b[best].to_numpy(), b[m].to_numpy())
        rows.append({"comparison": f"models ({BEST_SET})", "model": m, "a": best, "b": m,
                     "auc_a": d["auc_a"], "auc_b": d["auc_b"], "diff_b_minus_a": -d["auc_diff"],
                     "diff_ci_low": np.nan, "diff_ci_high": np.nan, "delong_p": d["p_value"]})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "statistical_tests.csv", index=False)
    return out


# ------------------------------------------------------------- figures ----
def _save(fig, name):
    plots.save(fig, FIGURES / name)
    plt.close(fig)


def set_figures(preds, summary, perf, fs, names):
    """ROC/PR of all models, confusion matrices of the top 4 (0.5 and F1 threshold) and calibration for one set."""
    models = MODEL_NAMES
    sb = preds[preds.model.isin(models)]
    _save(plots.plot_roc_pr_by_model(sb, models, fs), names[0])
    s = summary[summary.feature_set == fs]
    top4 = list(s.sort_values("cv_roc_auc_mean", ascending=False).model.head(4))
    _save(plots.plot_confusion_matrices(sb, top4, fs, s.set_index("model").threshold_f1.to_dict()), names[1])
    brier = perf[(perf.feature_set == fs) & (perf.metric == "brier") & (perf.threshold_type == "0.5")]
    _save(plots.plot_calibration(sb, models, fs, brier.set_index("model").estimate.to_dict()), names[2])


def figures(preds, summary, perf):
    models = MODEL_NAMES
    sb = preds[preds.model.isin(models)]
    _save(plots.plot_roc_pr_by_model(sb, models, BEST_SET), "f01_roc_pr_set_b_all_models.png")
    top4 = list(summary[summary.feature_set == BEST_SET].sort_values("cv_roc_auc_mean", ascending=False).model.head(4))
    _save(plots.plot_roc_pr_by_set(sb, top4, FEATURE_SETS), "f02_roc_pr_by_feature_set_top4.png")
    taus = summary[summary.feature_set == BEST_SET].set_index("model").threshold_f1.to_dict()
    _save(plots.plot_confusion_matrices(sb, top4, BEST_SET, taus), "f03_confusion_matrices_top4.png")
    brier = perf[(perf.feature_set == BEST_SET) & (perf.metric == "brier") & (perf.threshold_type == "0.5")]
    _save(plots.plot_calibration(sb, models, BEST_SET, brier.set_index("model").estimate.to_dict()),
          "f04_calibration_set_b.png")
    fp = perf[(perf.threshold_type == "0.5") & perf.model.isin(models)]
    prev = preds.y_true.mean()
    _save(plots.plot_metric_forest(fp, "roc_auc", models, FEATURE_SETS, baseline=0.5), "f05_roc_auc_forest.png")
    _save(plots.plot_metric_forest(fp, "pr_auc", models, FEATURE_SETS, baseline=prev), "f06_pr_auc_forest.png")
    _cv_bar(summary)
    set_figures(preds, summary, perf, "Set E", ("f23_roc_pr_set_e_all_models.png",
                                                 "f24_confusion_matrices_set_e_top4.png", "f25_calibration_set_e.png"))


def _cv_bar(summary):
    fig, ax = plt.subplots(figsize=(12, 4.4))
    x = np.arange(len(MODEL_NAMES))
    w = 0.8 / len(FEATURE_SETS)
    for k, fs in enumerate(FEATURE_SETS):
        s = summary[summary.feature_set == fs].set_index("model").loc[MODEL_NAMES]
        ax.bar(x + (k - (len(FEATURE_SETS) - 1) / 2) * w, s.cv_roc_auc_mean, w * 0.92, yerr=s.cv_roc_auc_std,
               capsize=1.5, color=plots.SET_COLORS[fs], label=fs)
    ax.set_xticks(x, [SHORT[m] for m in MODEL_NAMES])
    ax.set(ylim=(0.6, 0.92), ylabel="5-fold CV ROC-AUC (training)", title="E1  Cross-validated ROC-AUC (mean ± SD)")
    ax.legend(ncol=len(FEATURE_SETS), loc="upper left")
    fig.tight_layout()
    _save(fig, "f00_cv_roc_auc_e1.png")


def experiment_figures():
    e2 = pd.read_csv(TABLES / "e2_feature_selection.csv")
    stab = pd.read_csv(TABLES / "e2_selection_stability.csv", index_col=0)
    e3 = pd.read_csv(TABLES / "e3_class_imbalance.csv")
    e4 = pd.read_csv(TABLES / "e4_survey_weights.csv")
    e5 = pd.read_csv(TABLES / "e5_cross_cycle.csv")
    e6 = pd.read_csv(TABLES / "e6_feature_group_ablation.csv")

    # E2: AUC by selection method + stability heatmap
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    piv = e2.pivot(index="selection", columns="model", values="cv_roc_auc")
    nfeat = e2.groupby("selection").n_features.mean()
    piv = piv.loc[e2.selection.unique()]
    piv.plot.barh(ax=axes[0], width=0.8, color=plots.MODEL_COLORS[:piv.shape[1]])
    axes[0].set_yticklabels([f"{s}\n({nfeat[s]:.0f} features)" for s in piv.index], fontsize=8)
    axes[0].set(xlim=(0.70, 0.80), xlabel="5-fold CV ROC-AUC (selection refitted in every fold)",
                title="E2  Feature selection (Set B)", ylabel="")
    axes[0].legend(title="", fontsize=8, loc="lower right")
    axes[0].invert_yaxis()
    top = stab.drop(columns="mean_over_methods").head(20)
    im = axes[1].imshow(top.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axes[1].set_yticks(range(len(top)), top.index, fontsize=8)
    short = {"Filter": "Filter\n(corr + MI)", "Embedded": "Embedded\n(L1 LR)"}
    labels = [short.get(c.split(":")[0], "RFE\n(" + ("LR" if "logistic" in c else "RF") + ")") for c in top.columns]
    axes[1].set_xticks(range(top.shape[1]), labels, fontsize=8)
    axes[1].grid(False)
    axes[1].set_title("Selection frequency across folds and models (top 20)")
    fig.colorbar(im, ax=axes[1], fraction=0.03)
    fig.tight_layout()
    _save(fig, "f07_e2_feature_selection.png")

    # E3
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["roc_auc", "recall", "f1"]):
        piv = e3.pivot(index="model", columns="strategy", values=metric).loc[MODEL_NAMES]
        piv = piv[[c for c in ["None", "Class weights", "SMOTE"] if c in piv]]
        piv.index = [SHORT[m] for m in piv.index]
        piv.plot.bar(ax=ax, width=0.8, color=["#9cc3f0", "#4f94e6", "#0f4c99"], rot=0)
        ax.set(title=f"E3  CV {metric.replace('_', '-').upper()} (τ = 0.5)", ylim=(0.0, 1.0) if metric != "roc_auc" else (0.6, 0.8))
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "f08_e3_class_imbalance.png")

    # E4 / E5 / E6
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    sub = e4[e4.test_evaluation == "unweighted"].pivot(index="model", columns="training", values="roc_auc")
    sub.index = [SHORT[m] for m in sub.index]
    sub[["unweighted", "survey-weighted"]].plot.bar(ax=axes[0], color=["#9cc3f0", "#0f4c99"], rot=0, width=0.8)
    axes[0].set(ylim=(0.65, 0.85), ylabel="Test ROC-AUC (unweighted)", title="E4  Survey-weighted training")
    axes[0].legend(title="training", fontsize=8, loc="upper left", ncol=2)
    piv = e5.pivot(index="model", columns="direction", values="roc_auc").loc[MODEL_NAMES]
    piv.index = [SHORT[m] for m in piv.index]
    piv.plot.bar(ax=axes[1], color=["#4f94e6", "#0f4c99"], rot=0, width=0.8)
    axes[1].set(ylim=(0.65, 0.85), ylabel="ROC-AUC on the other cycle", title="E5  Cross-cycle transfer")
    axes[1].legend(title="", fontsize=8, loc="upper left", ncol=2)
    e6p = e6[~e6.removed_group.str.startswith("(none")].pivot(index="removed_group", columns="model",
                                                              values="delta_auc")
    e6p.plot.barh(ax=axes[2], color=plots.MODEL_COLORS[:e6p.shape[1]], width=0.8)
    axes[2].axvline(0, color=plots.GREY, lw=1)
    axes[2].set(xlabel="Δ CV ROC-AUC when the group is removed", ylabel="",
                title="E6  Feature-group ablation")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "f09_e4_e5_e6_sensitivity.png")

    # Importance
    odds = pd.read_csv(TABLES / "importance_lr_odds_ratios.csv")
    rf = pd.read_csv(TABLES / "importance_rf_importance.csv")
    perm = pd.read_csv(TABLES / "importance_permutation.csv")
    fig = plots.plot_importance_panels(odds, rf, perm, top=15, titles=(
        "Logistic Regression (Set B)", "Random Forest Gini importance (Set B)",
        f"Permutation importance: {perm.model.iloc[0]} (test set)"))
    _save(fig, "f10_feature_importance.png")


def run():
    TABLES.mkdir(parents=True, exist_ok=True)
    preds, summary = load_predictions()
    perf = performance_table(preds, summary)
    print(headline_table(perf).round(3).to_string())
    print(auc_by_set(preds).round(3).to_string())
    for fs in FEATURE_SETS:
        headline_table(perf, fs)
    st = statistical_tests(preds)
    print(st.round(4).to_string())
    figures(preds, summary, perf)
    experiment_figures()
    from src.pipeline.mlops_figure import draw
    draw()   # f11: proposed MLOps cycle (future work)
    print("figures saved to", FIGURES)


if __name__ == "__main__":
    run()
