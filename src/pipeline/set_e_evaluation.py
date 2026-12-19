"""E16: Set E (= Set D + clinical BMI), added on the lecturer's advice.

    python -m src.features.clinical_bmi           # once: builds data/processed/clinical_bmi.parquet
    python -m src.pipeline.set_e_evaluation        # about 15-20 minutes

Same protocol as E12-E14 for Set D: GridSearchCV tuning (5-fold CV ROC-AUC, training set
only), F1-optimal and Youden-J thresholds from out-of-fold training predictions, test-set
metrics with 1,000 bootstrap CIs, and repeated 5-fold CV x 10 with thresholds re-chosen
inside every fold. It also measures how much the wearable and lifestyle data add once BMI
is known, by comparing logistic regression on Set E with demographics + BMI only.

Outputs (new files only; nothing existing is overwritten):
  reports/tables/e16_set_e_cv_results.csv   tuned settings and CV ROC-AUC per model
  reports/tables/e16_test_metrics.csv       test metrics (both thresholds, with CIs)
  reports/tables/e16_repeated_cv.csv        every fold of the repeated CV
  reports/tables/e16_summary.csv            repeated-CV mean +- SD next to the test value
  reports/tables/e16_bmi_comparison.csv     LR: Set D, demographics + BMI, Set E (repeated CV)
  reports/figures/f23_roc_set_e.png         test ROC of all 8 models + repeated-CV mean ROC of LR
  data/processed/test_predictions_set_e.parquet
"""

from __future__ import annotations

import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import auc, confusion_matrix, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

from src.evaluation import plots  # noqa: E402
from src.evaluation.bootstrap import bootstrap_metrics  # noqa: E402
from src.evaluation.metrics import METRIC_NAMES  # noqa: E402
from src.features.feature_sets import BMI_COLS, columns_for  # noqa: E402
from src.models.classifiers import MODEL_NAMES, RANDOM_STATE, SHORT, get_models  # noqa: E402
from src.models.pipeline import (PROCESSED, ROOT, build_pipeline, load_dataset, load_split,  # noqa: E402
                                 oof_proba, tune, with_probabilities)
from src.pipeline.final_evaluation import choose_thresholds, repeated_cv  # noqa: E402

TABLES, FIGURES = ROOT / "reports" / "tables", ROOT / "reports" / "figures"
FS = "Set E"
BEST = "Logistic Regression"
BLUE, ORANGE, GREY = plots.MODEL_COLORS[0], plots.MODEL_COLORS[1], plots.GREY


def demographics_plus_bmi_drop() -> list[str]:
    """Columns to drop from Set E to keep demographics (Set 0) + BMI only."""
    keep = {c for g in columns_for("Set 0").values() for c in g} | set(BMI_COLS)
    return [c for g in columns_for(FS).values() for c in g if c not in keep]


def run(repeats: int = 10) -> None:
    warnings.filterwarnings("ignore")
    data = load_dataset()
    if "clinical_bmi" not in data:
        raise SystemExit("Run `python -m src.features.clinical_bmi` first.")
    X, Xt, y, yt = load_split(FS, data)
    print(f"{FS}: {X.shape[1]} raw columns, train {len(X)}, test {len(Xt)}", flush=True)

    tuned, test_rows, preds, cv_rows, params_of = [], [], [], [], {}
    for m in MODEL_NAMES:
        t0 = time.time()
        search = tune(FS, m, X, y)
        pipe = search.best_estimator_
        params_of[m] = search.best_params_
        tuned.append({"feature_set": FS, "model": m, "cv_roc_auc_mean": search.best_score_,
                      "cv_roc_auc_std": search.cv_results_["std_test_score"][search.best_index_],
                      "best_params": repr({k.replace("clf__", ""): v for k, v in search.best_params_.items()})})
        p_oof = oof_proba(pipe, X, y)
        p_test = with_probabilities(pipe).fit(X, y).predict_proba(Xt)[:, 1]
        taus = choose_thresholds(y, p_oof)
        for rule, tau in taus.items():
            b = bootstrap_metrics(yt, p_test, tau)
            row = {"feature_set": FS, "model": m, "threshold_rule": rule, "threshold": tau}
            for metric in METRIC_NAMES:
                row[metric] = b.loc[metric, "estimate"]
                row[f"{metric}_ci"] = f"[{b.loc[metric, 'ci_low']:.3f}, {b.loc[metric, 'ci_high']:.3f}]"
            test_rows.append(row)
        tau = taus["F1-optimal"]
        preds.append(pd.DataFrame({"SEQN": Xt.index, "model": m, "y_true": yt.values, "y_proba": p_test,
                                   "threshold": tau, "y_pred": (p_test >= tau).astype(int)}))
        cv = repeated_cv(clone(pipe), X, y, repeats)
        cv.insert(0, "model", m)
        cv.insert(0, "feature_set", FS)
        cv_rows.append(cv)
        print(f"  {SHORT[m]:4s} tuned CV {search.best_score_:.3f} | test AUC {roc_auc_score(yt, p_test):.3f} | "
              f"repeated CV {cv.roc_auc.mean():.3f} +- {cv.roc_auc.std():.3f} ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame(tuned).round(4).to_csv(TABLES / "e16_set_e_cv_results.csv", index=False)
    test = pd.DataFrame(test_rows)
    test.round(4).to_csv(TABLES / "e16_test_metrics.csv", index=False)
    cv = pd.concat(cv_rows, ignore_index=True)
    cv.round(4).to_csv(TABLES / "e16_repeated_cv.csv", index=False)
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(PROCESSED / "test_predictions_set_e.parquet", index=False)

    keys = ["feature_set", "model", "threshold_rule"]
    agg = cv.groupby(keys)[METRIC_NAMES].agg(["mean", "std"])
    agg.columns = [f"{m}_cv_{'mean' if s == 'mean' else 'sd'}" for m, s in agg.columns]
    tst = test.set_index(keys)[["threshold"] + METRIC_NAMES]
    tst.columns = ["threshold_test"] + [f"{m}_test" for m in METRIC_NAMES]
    agg.join(tst).reset_index().round(4).to_csv(TABLES / "e16_summary.csv", index=False)

    # how much do wearable + lifestyle add once BMI is known? (LR, same repeated folds)
    params = params_of[BEST]
    rows = []
    for label, drop in [("Demographics + clinical BMI", demographics_plus_bmi_drop()), ("Set E (all)", [])]:
        pipe = build_pipeline(FS, get_models()[BEST], drop_columns=drop).set_params(**params)
        r = repeated_cv(pipe, X, y, repeats)
        r = r[r.threshold_rule == "F1-optimal"]
        rows.append({"inputs": label, "roc_auc_mean": r.roc_auc.mean(), "roc_auc_sd": r.roc_auc.std()})
    e14 = pd.read_csv(TABLES / "e14_final_summary.csv")
    d = e14[(e14.feature_set == "Set D") & (e14.model == BEST) & (e14.threshold_rule == "F1-optimal")].iloc[0]
    rows.insert(0, {"inputs": "Set D (no BMI)", "roc_auc_mean": d.roc_auc_cv_mean, "roc_auc_sd": d.roc_auc_cv_sd})
    comp = pd.DataFrame(rows).round(4)
    comp.to_csv(TABLES / "e16_bmi_comparison.csv", index=False)
    print(comp.to_string(index=False), flush=True)

    roc_figure(pred, X, y, params, repeats)


def roc_figure(pred, X, y, params, repeats) -> None:
    colors = plots.model_colors(MODEL_NAMES)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.3))
    for m in MODEL_NAMES:
        g = pred[pred.model == m]
        fpr, tpr, _ = roc_curve(g.y_true, g.y_proba)
        a.plot(fpr, tpr, color=colors[m], lw=1.6, label=f"{m}  AUC {auc(fpr, tpr):.3f}")
    a.plot([0, 1], [0, 1], ls="--", lw=1, color=GREY, label="Random classifier  AUC 0.500")
    a.set(title="Test-set ROC curves, Set E = Set D + clinical BMI (n = 741)", xlabel="False positive rate",
          ylabel="True positive rate", xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    a.legend(loc="lower right", fontsize=8)

    grid = np.linspace(0, 1, 201)
    tprs, aucs = [], []
    pipe = build_pipeline(FS, get_models()[BEST]).set_params(**params)
    for tr, va in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=RANDOM_STATE).split(X, y):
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
    g = pred[pred.model == BEST]
    tn, fp, fn, tp = confusion_matrix(g.y_true, g.y_pred).ravel()
    b.scatter([fp / (fp + tn)], [tp / (tp + fn)], s=70, color=ORANGE, zorder=5,
              label=f"Chosen threshold τ = {g.threshold.iloc[0]:.2f} on test: recall {tp / (tp + fn):.2f}, "
                    f"FPR {fp / (fp + tn):.2f}")
    b.plot([0, 1], [0, 1], ls="--", lw=1, color=GREY, label="Random classifier  AUC 0.500")
    b.set(title="Logistic regression, Set E: repeated 5-fold CV × 10", xlabel="False positive rate",
          ylabel="True positive rate", xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
    b.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    plots.save(fig, FIGURES / "f23_roc_set_e.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
