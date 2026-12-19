"""Final evaluation (E12-E14): balanced threshold, Set D on the test set, repeated CV.

    python -m src.pipeline.final_evaluation                 # everything (~15-25 min)
    python -m src.pipeline.final_evaluation --repeats 3     # quicker repeated CV

E12  Test-set metrics for Set B and Set D, all 8 models, at two thresholds:
     - F1-optimal (the main analysis so far): favours recall
     - Youden J (new): maximises recall + specificity, so both classes count equally
     Both thresholds are chosen on out-of-fold TRAINING predictions only.
     Set B reuses the E1 hyperparameters; Set D is tuned here with the same
     GridSearchCV (5-fold CV ROC-AUC on the training set).
E13  Repeated 5-fold CV (10 repeats = 50 folds) on the TRAINING set. In every
     fold the thresholds are re-chosen on an inner 3-fold CV of that fold's
     training part, so the validation fold is never used to pick anything.
     Gives mean +- SD for every metric, a more reliable figure than one test split.
E14  Summary: repeated-CV mean +- SD next to the test value, Youden threshold.

Outputs (new files only; nothing existing is overwritten):
  reports/tables/e12_set_d_cv_results.csv, e12_test_metrics.csv,
  reports/tables/e13_repeated_cv.csv, e14_final_summary.csv,
  reports/figures/f18_final_metrics.png
"""

from __future__ import annotations

import argparse
import ast
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict  # noqa: E402

from src.evaluation import plots  # noqa: E402
from src.evaluation.bootstrap import bootstrap_metrics  # noqa: E402
from src.evaluation.metrics import METRIC_NAMES, classification_metrics  # noqa: E402
from src.models.classifiers import MODEL_NAMES, RANDOM_STATE, SHORT, get_models  # noqa: E402
from src.models.pipeline import (ROOT, best_f1_threshold, build_pipeline, load_dataset,  # noqa: E402
                                 load_split, oof_proba, tune, with_probabilities)

TABLES, FIGURES = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
SETS = ["Set B", "Set D"]
RULES = ["F1-optimal", "Youden J"]


def youden_threshold(y_true, proba) -> float:
    """Threshold maximising Youden's J = recall + specificity - 1 (= TPR - FPR)."""
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    j = tpr - fpr
    j[~np.isfinite(thresholds)] = -np.inf          # the first ROC point has threshold = inf
    return float(thresholds[np.argmax(j)])


def choose_thresholds(y_true, proba) -> dict:
    return {"F1-optimal": best_f1_threshold(y_true, proba), "Youden J": youden_threshold(y_true, proba)}


# ------------------------------------------------------- hyperparameters ----
def best_params(feature_set: str, X, y) -> dict:
    """{model: {'clf__...': value}}. Set B: the E1 result. Other sets: GridSearchCV here."""
    if feature_set == "Set B":
        e1 = pd.read_csv(TABLES / "e1_cv_results.csv")
        e1 = e1[e1.feature_set == feature_set]
        return {r.model: {f"clf__{k}": v for k, v in ast.literal_eval(r.best_params).items()}
                for r in e1.itertuples()}
    rows, out = [], {}
    for m in MODEL_NAMES:
        t0 = time.time()
        search = tune(feature_set, m, X, y)
        out[m] = search.best_params_
        rows.append({"feature_set": feature_set, "model": m,
                     "cv_roc_auc_mean": search.best_score_,
                     "cv_roc_auc_std": search.cv_results_["std_test_score"][search.best_index_],
                     "best_params": repr({k.replace("clf__", ""): v for k, v in search.best_params_.items()}),
                     "tuning_seconds": round(time.time() - t0, 1)})
        print(f"  tuned {feature_set} {m:30s} CV AUC {search.best_score_:.4f} ({rows[-1]['tuning_seconds']}s)",
              flush=True)
    pd.DataFrame(rows).round(4).to_csv(TABLES / f"e12_{feature_set.lower().replace(' ', '_')}_cv_results.csv",
                                       index=False)
    return out


def pipeline_for(feature_set: str, model: str, params: dict):
    return build_pipeline(feature_set, get_models()[model]).set_params(**params)


# ------------------------------------------------------------- E12 test ----
def test_metrics(feature_set: str, model: str, pipe, X, y, Xt, yt) -> list[dict]:
    p_oof = oof_proba(pipe, X, y)
    p_test = with_probabilities(pipe).fit(X, y).predict_proba(Xt)[:, 1]
    rows = []
    for rule, tau in choose_thresholds(y, p_oof).items():
        b = bootstrap_metrics(yt, p_test, tau)
        row = {"feature_set": feature_set, "model": model, "threshold_rule": rule, "threshold": tau}
        for metric in METRIC_NAMES:
            row[metric] = b.loc[metric, "estimate"]
            row[f"{metric}_ci"] = f"[{b.loc[metric, 'ci_low']:.3f}, {b.loc[metric, 'ci_high']:.3f}]"
        rows.append(row)
    return rows


# ---------------------------------------------------- E13 repeated CV ----
def _one_fold(pipe, X, y, train_idx, val_idx, repeat: int, fold: int) -> list[dict]:
    warnings.filterwarnings("ignore")
    Xtr, ytr, Xva, yva = X.iloc[train_idx], y.iloc[train_idx], X.iloc[val_idx], y.iloc[val_idx]
    inner = StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE)
    p_inner = cross_val_predict(with_probabilities(pipe), Xtr, ytr, cv=inner, method="predict_proba")[:, 1]
    p_val = with_probabilities(pipe).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    return [{"repeat": repeat, "fold": fold, "threshold_rule": rule, "threshold": tau,
             **classification_metrics(yva, p_val, tau)}
            for rule, tau in choose_thresholds(ytr, p_inner).items()]


def repeated_cv(pipe, X, y, repeats: int, n_jobs: int = -1) -> pd.DataFrame:
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=RANDOM_STATE)
    jobs = (delayed(_one_fold)(clone(pipe), X, y, tr, va, i // 5, i % 5)
            for i, (tr, va) in enumerate(rskf.split(X, y)))
    return pd.DataFrame([r for rows in Parallel(n_jobs=n_jobs)(jobs) for r in rows])


# ------------------------------------------------------------- figure ----
def figure(summary: pd.DataFrame) -> None:
    show = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "Balanced acc.", "ROC-AUC"]
    lr = summary[(summary.model == "Logistic Regression")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, rule in zip(axes, RULES):
        x = np.arange(len(show))
        for k, fs in enumerate(SETS):
            r = lr[(lr.feature_set == fs) & (lr.threshold_rule == rule)].iloc[0]
            mean = [r[f"{m}_cv_mean"] for m in show]
            sd = [r[f"{m}_cv_sd"] for m in show]
            test = [r[f"{m}_test"] for m in show]
            ax.bar(x + (k - 0.5) * 0.38, mean, 0.38, yerr=sd, capsize=3, color=plots.MODEL_COLORS[k],
                   label=f"{fs}: repeated CV (mean ± SD)")
            ax.scatter(x + (k - 0.5) * 0.38, test, color="black", marker="D", s=18, zorder=3,
                       label="test set" if k == 0 else None)
        ax.set_xticks(x, labels, rotation=20)
        ax.set_ylim(0.4, 0.95)
        ax.set_title(f"Logistic regression, {rule} threshold")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    plots.save(fig, FIGURES / "f18_final_metrics.png")
    plt.close(fig)


# ---------------------------------------------------------------- run ----
def run(repeats: int = 10, sets=SETS) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    data = load_dataset()
    test_rows, cv_rows = [], []
    for fs in sets:
        X, Xt, y, yt = load_split(fs, data)
        print(f"{fs}: {X.shape[1]} columns, train {len(X)}, test {len(Xt)}", flush=True)
        params = best_params(fs, X, y)
        for m in MODEL_NAMES:
            t0 = time.time()
            pipe = pipeline_for(fs, m, params[m])
            test_rows += test_metrics(fs, m, pipe, X, y, Xt, yt)
            cv = repeated_cv(pipe, X, y, repeats)
            cv.insert(0, "model", m)
            cv.insert(0, "feature_set", fs)
            cv_rows.append(cv)
            yj = test_rows[-1]
            print(f"  {fs} {SHORT[m]:4s} test (Youden) acc {yj['accuracy']:.3f} prec {yj['precision']:.3f} "
                  f"rec {yj['recall']:.3f} f1 {yj['f1']:.3f} auc {yj['roc_auc']:.3f} | repeated-CV AUC "
                  f"{cv.roc_auc.mean():.3f} ± {cv.roc_auc.std():.3f} ({time.time() - t0:.0f}s)", flush=True)

    test = pd.DataFrame(test_rows)
    test.round(4).to_csv(TABLES / "e12_test_metrics.csv", index=False)
    cv = pd.concat(cv_rows, ignore_index=True)
    cv.round(4).to_csv(TABLES / "e13_repeated_cv.csv", index=False)

    keys = ["feature_set", "model", "threshold_rule"]
    agg = cv.groupby(keys)[METRIC_NAMES].agg(["mean", "std"])
    agg.columns = [f"{m}_cv_{'mean' if s == 'mean' else 'sd'}" for m, s in agg.columns]
    tst = test.set_index(keys)[["threshold"] + METRIC_NAMES]
    tst.columns = ["threshold_test"] + [f"{m}_test" for m in METRIC_NAMES]
    summary = agg.join(tst).reset_index()
    order = {m: i for i, m in enumerate(MODEL_NAMES)}
    summary = summary.sort_values(["feature_set", "threshold_rule", "model"],
                                  key=lambda s: s.map(order) if s.name == "model" else s)
    summary.round(4).to_csv(TABLES / "e14_final_summary.csv", index=False)
    figure(summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--sets", nargs="+", default=SETS)
    a = ap.parse_args()
    run(a.repeats, a.sets)
