"""Figures and tables for the final feature set (Set D = Set B + family history, alcohol, diet).

    python -m src.pipeline.set_d_figures          # about 6-8 minutes

The earlier figures (f01, f03, f13, f14, f16) were made for Set B, before Set D became the
final model. This script makes the same views for Set D. It uses the Set D hyperparameters
chosen by GridSearchCV in E12 (reports/tables/e12_set_d_cv_results.csv) and re-chooses each
F1-optimal threshold on out-of-fold TRAINING predictions, exactly as the training stage does.

Outputs (new files only; nothing existing is overwritten):
  data/processed/test_predictions_set_d.parquet   SEQN, model, y_true, y_proba, threshold, y_pred
  reports/figures/f19_roc_set_d.png               test ROC of all 8 models + repeated-CV mean ROC of LR
  reports/figures/f20_confusion_set_d.png         confusion matrices at 0.5 and at the F1 threshold
  reports/figures/f21_validation_curves_set_d.png validation curves (LR C, SVM C, tree depth)
  reports/figures/f22_error_analysis_set_d.png    who the final model misses
  reports/tables/e15_overfitting_set_d.csv        train vs CV ROC-AUC for all 8 models
  reports/tables/e15_threshold_effect_set_d.csv   confusion counts at 0.5 and at the F1 threshold
  reports/tables/e15_miss_rate_by_group_set_d.csv miss and false-alarm rates by age, sex, race
"""

from __future__ import annotations

import ast
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import auc, confusion_matrix, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, validation_curve  # noqa: E402

from src.evaluation import plots  # noqa: E402
from src.models.classifiers import MODEL_NAMES, RANDOM_STATE, SHORT, get_models  # noqa: E402
from src.models.pipeline import (PROCESSED, ROOT, best_f1_threshold, build_pipeline, cv_splitter,  # noqa: E402
                                 load_dataset, load_split, oof_proba, with_probabilities)

TABLES, FIGURES = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
FS = "Set D"
BEST = "Logistic Regression"
BLUE, ORANGE, GREY = plots.MODEL_COLORS[0], plots.MODEL_COLORS[1], plots.GREY


def set_d_params() -> dict:
    e = pd.read_csv(TABLES / "e12_set_d_cv_results.csv")
    return {r.model: {f"clf__{k}": v for k, v in ast.literal_eval(r.best_params).items()} for r in e.itertuples()}


def pipeline_for(model: str, params: dict):
    return build_pipeline(FS, get_models()[model]).set_params(**params)


def save(fig, name: str) -> None:
    fig.tight_layout()
    plots.save(fig, FIGURES / name)
    plt.close(fig)


# ------------------------------------------------------- test predictions ----
def predictions(X, y, Xt, yt, params) -> pd.DataFrame:
    rows = []
    for m in MODEL_NAMES:
        pipe = pipeline_for(m, params[m])
        tau = best_f1_threshold(y, oof_proba(pipe, X, y))
        p = with_probabilities(pipe).fit(X, y).predict_proba(Xt)[:, 1]
        rows.append(pd.DataFrame({"SEQN": Xt.index, "model": m, "y_true": yt.values, "y_proba": p,
                                  "threshold": tau, "y_pred": (p >= tau).astype(int)}))
        print(f"  {SHORT[m]:4s} tau {tau:.3f}  test AUC {roc_auc_score(yt, p):.3f}", flush=True)
    preds = pd.concat(rows, ignore_index=True)
    preds.to_parquet(PROCESSED / "test_predictions_set_d.parquet", index=False)
    return preds


# ------------------------------------------------------------------ f19 ----
def roc_figure(preds, X, y, params, repeats: int = 10) -> None:
    colors = plots.model_colors(MODEL_NAMES)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.3))

    for m in MODEL_NAMES:
        g = preds[preds.model == m]
        fpr, tpr, _ = roc_curve(g.y_true, g.y_proba)
        a.plot(fpr, tpr, color=colors[m], lw=1.6, label=f"{m}  AUC {auc(fpr, tpr):.3f}")
    a.plot([0, 1], [0, 1], ls="--", lw=1, color=GREY, label="Random classifier  AUC 0.500")
    a.set(title="Test-set ROC curves, Set D (n = 741)", xlabel="False positive rate",
          ylabel="True positive rate", xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    a.legend(loc="lower right", fontsize=8)

    # repeated 5-fold CV on the training set: one ROC per fold, averaged on a common FPR grid
    grid = np.linspace(0, 1, 201)
    tprs, aucs = [], []
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=RANDOM_STATE)
    pipe = pipeline_for(BEST, params[BEST])
    for tr, va in rskf.split(X, y):
        p = clone(pipe).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
        fpr, tpr, _ = roc_curve(y.iloc[va], p)
        t = np.interp(grid, fpr, tpr)
        t[0] = 0.0
        tprs.append(t)
        aucs.append(auc(fpr, tpr))
    mean, sd = np.mean(tprs, axis=0), np.std(tprs, axis=0)
    mean[-1] = 1.0
    b.fill_between(grid, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=BLUE, alpha=0.18, lw=0,
                   label="± 1 SD across folds")
    b.plot(grid, mean, color=BLUE, lw=2.4,
           label=f"Logistic regression, mean of {5 * repeats} CV folds  AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    g = preds[preds.model == BEST]
    tau = g.threshold.iloc[0]
    tn, fp, fn, tp = confusion_matrix(g.y_true, g.y_pred).ravel()
    b.scatter([fp / (fp + tn)], [tp / (tp + fn)], s=70, color=ORANGE, zorder=5,
              label=f"Chosen threshold τ = {tau:.2f} on test: recall {tp / (tp + fn):.2f}, FPR {fp / (fp + tn):.2f}")
    b.plot([0, 1], [0, 1], ls="--", lw=1, color=GREY, label="Random classifier  AUC 0.500")
    b.set(title="Final model: repeated 5-fold CV × 10 (training set)", xlabel="False positive rate",
          ylabel="True positive rate", xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    b.legend(loc="lower right", fontsize=8)
    save(fig, "f19_roc_set_d.png")
    print(f"  repeated-CV ROC AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}", flush=True)


# ------------------------------------------------------------------ f20 ----
def confusion_figure(preds) -> pd.DataFrame:
    show = [BEST, "Linear Discriminant Analysis", "Support Vector Machine", "Gradient Boosting"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    rows = []
    for j, m in enumerate(show):
        g = preds[preds.model == m]
        for i, (label, tau) in enumerate([("0.5", 0.5), ("F1", g.threshold.iloc[0])]):
            cm = confusion_matrix(g.y_true, (g.y_proba >= tau).astype(int))
            tn, fp, fn, tp = cm.ravel()
            rows.append({"model": m, "threshold_rule": label, "threshold": tau, "TN": tn, "FP": fp, "FN": fn,
                         "TP": tp, "recall": tp / (tp + fn), "precision": tp / (tp + fp),
                         "accuracy": (tp + tn) / cm.sum()})
            ax = axes[i, j]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
            for (r, c), v in np.ndenumerate(cm):
                ax.text(c, r, str(v), ha="center", va="center", fontsize=13, fontweight="bold",
                        color="white" if v > cm.max() * 0.6 else "#1b1b1b")
            ax.set_xticks([0, 1], ["Low risk", "At risk"])
            ax.set_yticks([0, 1], ["Low risk", "At risk"])
            ax.grid(False)
            ax.set_title(f"{SHORT[m]} · threshold {'0.50' if label == '0.5' else f'{tau:.2f} (F1)'}\n"
                         f"recall {tp / (tp + fn):.2f} · precision {tp / (tp + fp):.2f}", fontsize=9)
            if j == 0:
                ax.set_ylabel("Actual")
            if i == 1:
                ax.set_xlabel("Predicted")
    fig.suptitle("Set D test set: default 0.5 threshold (top) vs F1 threshold from training folds (bottom)",
                 fontweight="bold")
    save(fig, "f20_confusion_set_d.png")
    t = pd.DataFrame(rows).round(4)
    t.to_csv(TABLES / "e15_threshold_effect_set_d.csv", index=False)
    return t


# ------------------------------------------------------- overfitting ----
def overfitting(X, y, preds, params) -> pd.DataFrame:
    rows = []
    for m in MODEL_NAMES:
        r = cross_validate(pipeline_for(m, params[m]), X, y, cv=cv_splitter(), scoring="roc_auc",
                           return_train_score=True, n_jobs=-1)
        g = preds[preds.model == m]
        rows.append({"model": m, "train_auc": r["train_score"].mean(), "cv_auc": r["test_score"].mean(),
                     "cv_std": r["test_score"].std(), "gap": r["train_score"].mean() - r["test_score"].mean(),
                     "test_auc": roc_auc_score(g.y_true, g.y_proba)})
    t = pd.DataFrame(rows).sort_values("gap")
    t["verdict"] = np.select([t.gap < 0.03, t.gap < 0.10], ["good fit", "mild overfitting"], "strong overfitting")
    t.round(4).to_csv(TABLES / "e15_overfitting_set_d.csv", index=False)
    print(t.round(3).to_string(index=False), flush=True)
    return t


CURVES = [  # model, parameter, values, log scale
    (BEST, "C", np.logspace(-3, 3, 10), True),
    ("Support Vector Machine", "C", np.logspace(-2, 5, 8), True),
    ("Decision Tree", "max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 14, 20], False),
]


def validation_figure(X, y, params) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for ax, (m, par, values, log) in zip(axes, CURVES):
        p = dict(params[m])
        chosen = p[f"clf__{par}"]
        label = {"C": "C  (small = strong regularisation)", "max_depth": "max_depth"}[par]
        if m == "Support Vector Machine":
            label = f"C  (RBF kernel, gamma = {p['clf__gamma']})"
        if m == "Decision Tree":
            p["clf__min_samples_leaf"] = 1           # show the pure effect of depth
            label = "max_depth  (min_samples_leaf = 1)"
        tr, cv = validation_curve(pipeline_for(m, p), X, y, param_name=f"clf__{par}", param_range=values,
                                  cv=cv_splitter(), scoring="roc_auc", n_jobs=-1)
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
    fig.suptitle("Validation curves (Set D): left = underfitting, widening gap = overfitting", fontweight="bold")
    save(fig, "f21_validation_curves_set_d.png")


# ------------------------------------------------------ error analysis ----
def error_figure(preds, data) -> pd.DataFrame:
    g = preds[preds.model == BEST].set_index("SEQN").join(data[["age", "female", "race", "peak_1min_mims"]])
    tau = g.threshold.iloc[0]
    pos = g[g.y_true == 1]
    rows = []
    d = g.assign(age_group=pd.cut(g.age, [19, 39, 59, 120], labels=["20-39", "40-59", "60+"]).astype(str),
                 sex=g.female.map({0: "male", 1: "female"}))
    for by in ["age_group", "sex", "race"]:
        for lvl, s in d.groupby(by):
            p, n = s[s.y_true == 1], s[s.y_true == 0]
            rows.append({"group": by, "level": lvl, "n_at_risk": len(p), "n_missed": int((p.y_pred == 0).sum()),
                         "miss_rate": (p.y_pred == 0).mean() if len(p) else np.nan,
                         "false_alarm_rate": (n.y_pred == 1).mean() if len(n) else np.nan})
    groups = pd.DataFrame(rows)
    groups.round(4).to_csv(TABLES / "e15_miss_rate_by_group_set_d.csv", index=False)

    fn, tp = pos[pos.y_pred == 0], pos[pos.y_pred == 1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for name, s, col in [("caught (TP)", tp, BLUE), ("missed (FN)", fn, ORANGE)]:
        axes[0].scatter(s.age, s.peak_1min_mims, s=16, alpha=0.75, color=col, label=f"{name}, n = {len(s)}")
    axes[0].set(xlabel="Age (years)", ylabel="Peak 1-min activity (MIMS)", title="At-risk test people (Set D, LR)")
    axes[0].legend()
    gg = groups[groups.group.isin(["age_group", "sex"])]
    axes[1].bar(gg.level, gg.miss_rate * 100, color=ORANGE)
    for i, r in enumerate(gg.itertuples()):
        axes[1].text(i, r.miss_rate * 100 + 0.8, f"{r.n_missed}/{r.n_at_risk}", ha="center", fontsize=8)
    axes[1].set(ylabel="% of at-risk people missed", title="Miss rate by group (test)")
    axes[2].hist(fn.y_proba, bins=np.arange(0, tau + 0.025, 0.025), color=ORANGE)
    axes[2].axvline(tau, color=GREY, ls="--", lw=1, label=f"threshold {tau:.3f}")
    axes[2].set(xlabel="Predicted risk", ylabel="Missed people", title="How close were the misses?")
    axes[2].legend(loc="upper left")
    save(fig, "f22_error_analysis_set_d.png")
    print(f"  missed {len(fn)} of {len(pos)}; median age missed {fn.age.median():.0f} vs caught {tp.age.median():.0f}; "
          f"scored 0.20+ : {(fn.y_proba >= 0.20).sum()}", flush=True)
    print(groups.round(3).to_string(index=False), flush=True)
    return groups


def run() -> None:
    warnings.filterwarnings("ignore")
    data = load_dataset()
    X, Xt, y, yt = load_split(FS, data)
    params = set_d_params()
    print("Set D test predictions", flush=True)
    preds = predictions(X, y, Xt, yt, params)
    roc_figure(preds, X, y, params)
    print(confusion_figure(preds).to_string(index=False), flush=True)
    overfitting(X, y, preds, params)
    validation_figure(X, y, params)
    error_figure(preds, data)


if __name__ == "__main__":
    run()
