"""Stage 3: evaluate the trained models on the held-out test set.

The best model is chosen by training cross-validation ROC-AUC, not by the test set.

Outputs (reports/tables, reports/figures)
  model_performance.csv        one row per model: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier
  metrics_with_ci.csv          every metric with a 95% bootstrap CI at three thresholds
  delong_tests.csv             best model vs every other model (test ROC-AUC)
  feature_importance_*.csv     LR odds ratios, permutation importance (single features and groups)
  f01 ... f07 figures

Run:  python -m src.pipeline.evaluate_stage
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from src.config import FEATURE_GROUPS, FIGURES, MODELS_DIR, PROCESSED, RANDOM_STATE, TABLES
from src.evaluation import plots
from src.evaluation.bootstrap import bootstrap_metrics
from src.evaluation.metrics import delong_test
from src.models.classifiers import MODEL_NAMES
from src.models.pipeline import feature_names, load_split


def metrics_with_ci(test: pd.DataFrame, cv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in cv.iterrows():
        g = test[test.model == r.model]
        for kind, t in [("accuracy-optimal", r.threshold_accuracy), ("F1-optimal", r.threshold_f1), ("0.5", 0.5)]:
            b = bootstrap_metrics(g.y_true.to_numpy(), g.y_proba.to_numpy(), threshold=t)
            for metric, v in b.iterrows():
                rows.append({"model": r.model, "threshold_type": kind, "threshold": t, "metric": metric, **v})
    return pd.DataFrame(rows)


def performance_table(ci: pd.DataFrame, cv: pd.DataFrame) -> pd.DataFrame:
    p = ci[ci.threshold_type == "accuracy-optimal"].pivot(index="model", columns="metric", values="estimate")
    auc = ci[(ci.threshold_type == "accuracy-optimal") & (ci.metric == "roc_auc")].set_index("model")
    c = cv.set_index("model")
    t = pd.DataFrame({
        "CV ROC-AUC": c.cv_roc_auc, "Test ROC-AUC": p.roc_auc,
        "ROC-AUC 95% CI": auc.ci_low.round(3).astype(str) + "-" + auc.ci_high.round(3).astype(str),
        "PR-AUC": p.pr_auc, "Threshold": c.threshold_accuracy, "Accuracy": p.accuracy, "Precision": p.precision,
        "Recall": p.recall, "F1": p.f1, "Balanced acc.": p.balanced_accuracy, "Brier": p.brier})
    return t.loc[[m for m in c.index]].sort_values("CV ROC-AUC", ascending=False)


def run() -> dict:
    cv = pd.read_parquet(PROCESSED / "cv_results.parquet")
    test = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    fitted = joblib.load(MODELS_DIR / "final_models.joblib")
    X_train, X_test, y_train, y_test = load_split()
    TABLES.mkdir(parents=True, exist_ok=True)

    ci = metrics_with_ci(test, cv)
    ci.round(4).to_csv(TABLES / "metrics_with_ci.csv", index=False)
    perf = performance_table(ci, cv)
    perf.round(3).to_csv(TABLES / "model_performance.csv")
    print(perf.round(3).to_string())

    models = [m for m in MODEL_NAMES if m in set(cv.model)]
    best = cv[cv.model.isin(models)].sort_values("cv_roc_auc", ascending=False).model.iloc[0]
    p = {m: test[test.model == m].set_index("SEQN").loc[X_test.index, "y_proba"].to_numpy() for m in models}
    dl = pd.DataFrame([{"model_a": best, "model_b": m, **delong_test(y_test.to_numpy(), p[best], p[m])}
                       for m in models if m != best])
    dl.round(4).to_csv(TABLES / "delong_tests.csv", index=False)

    # feature importance: LR odds ratios (per standardised unit) and permutation importance of the best model
    lr = fitted["Logistic Regression"]
    lr_clf = lr.named_steps["clf"]
    odds = pd.Series(np.exp(lr_clf.coef_[0]), index=feature_names(lr), name="odds_ratio").sort_values()
    odds.to_csv(TABLES / "feature_importance_lr_odds_ratios.csv")
    perm = permutation_importance(fitted[best], X_test, y_test, scoring="roc_auc", n_repeats=20,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=X_test.columns, name="auc_drop").sort_values(ascending=False)
    perm_s.to_csv(TABLES / "feature_importance_permutation.csv")
    rng = np.random.default_rng(RANDOM_STATE)
    base = roc_auc_score(y_test, fitted[best].predict_proba(X_test)[:, 1])
    grp = {}
    for g, cols in FEATURE_GROUPS.items():
        drops = []
        for _ in range(20):
            Xp = X_test.copy()
            Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(Xp))]       # shuffle the group together
            drops.append(base - roc_auc_score(y_test, fitted[best].predict_proba(Xp)[:, 1]))
        grp[g] = np.mean(drops)
    grp = pd.Series(grp, name="auc_drop").sort_values(ascending=False)
    share = (grp.clip(lower=0) / grp.clip(lower=0).sum() * 100).rename("share_%")
    pd.concat([grp, share], axis=1).round(4).to_csv(TABLES / "feature_group_importance.csv")

    # figures
    plots.save(plots.roc_pr(test, models), FIGURES / "f01_roc_pr_curves.png")
    plots.save(plots.metric_bars(ci[ci.threshold_type == "accuracy-optimal"], "accuracy", "accuracy"),
               FIGURES / "f02_test_accuracy.png")
    plots.save(plots.metric_bars(ci[ci.threshold_type == "accuracy-optimal"], "roc_auc", "ROC-AUC"),
               FIGURES / "f03_test_roc_auc.png")
    tau = float(cv.set_index("model").loc[best, "threshold_accuracy"])
    plots.save(plots.confusion(y_test, p[best], tau, best), FIGURES / "f04_confusion_matrix_best.png")
    plots.save(plots.calibration(test, models), FIGURES / "f05_calibration.png")
    plots.save(plots.importance(perm_s, f"Permutation importance ({best}, test set)", "Drop in ROC-AUC"),
               FIGURES / "f06_permutation_importance.png")
    plots.save(plots.importance(grp, f"Feature-group importance ({best})", "Drop in ROC-AUC when the group is shuffled"),
               FIGURES / "f07_group_importance.png")
    plots.save(plots.overfitting(cv, perf.loc[models, "Test ROC-AUC"]), FIGURES / "f08_overfitting_check.png")

    out = {"best_model": best, "threshold": tau,
           **{k: round(float(v), 4) for k, v in perf.loc[best, ["Accuracy", "Precision", "Recall", "F1",
                                                                  "Test ROC-AUC"]].items()}}
    (TABLES / "best_model.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
