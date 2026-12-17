"""Stage 2 (experiment E1): tune 8 classifiers on Set 0 / A / B, score the test set once.

Run:  python -m src.pipeline.train_stage
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from src.features.feature_sets import FEATURE_SETS
from src.models.classifiers import MODEL_NAMES, baseline_model
from src.models.pipeline import (PROCESSED, ROOT, best_f1_threshold, load_dataset, load_split, oof_proba,
                                 tune, with_probabilities)

MODELS_DIR = ROOT / "models"
TABLES = ROOT / "reports" / "tables"


def run(feature_sets=FEATURE_SETS, models=MODEL_NAMES) -> pd.DataFrame:
    data = load_dataset()
    summary, oof_rows, test_rows, fitted = [], [], [], {}
    for fs in feature_sets:
        X, Xt, y, yt = load_split(fs, data)
        fitted[fs] = {}
        for name in models:
            t0 = time.time()
            search = tune(fs, name, X, y)
            best = search.best_index_
            final = with_probabilities(search.best_estimator_).fit(X, y)
            p_oof = oof_proba(search.best_estimator_, X, y)
            tau = best_f1_threshold(y, p_oof)
            p_test = final.predict_proba(Xt)[:, 1]
            fitted[fs][name] = final
            params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
            summary.append({"feature_set": fs, "model": name,
                            "cv_roc_auc_mean": search.cv_results_["mean_test_score"][best],
                            "cv_roc_auc_std": search.cv_results_["std_test_score"][best],
                            "best_params": repr(params), "threshold_f1": tau,
                            "tuning_seconds": round(time.time() - t0, 1)})
            oof_rows.append(pd.DataFrame({"SEQN": X.index, "feature_set": fs, "model": name, "y_true": y.values,
                                          "y_proba": p_oof, "y_pred": (p_oof >= tau).astype(int)}))
            test_rows.append(pd.DataFrame({"SEQN": Xt.index, "feature_set": fs, "model": name,
                                           "y_true": yt.values, "y_proba": p_test,
                                           "y_pred": (p_test >= tau).astype(int)}))
            print(f"{fs:6s} {name:30s} CV AUC {summary[-1]['cv_roc_auc_mean']:.3f} "
                  f"± {summary[-1]['cv_roc_auc_std']:.3f}  tau={tau:.3f}  ({summary[-1]['tuning_seconds']}s)",
                  flush=True)
        # majority-class lower bound
        base = baseline_model().fit(X, y)
        p = base.predict_proba(Xt)[:, 1]
        test_rows.append(pd.DataFrame({"SEQN": Xt.index, "feature_set": fs, "model": "Majority class",
                                       "y_true": yt.values, "y_proba": p, "y_pred": np.zeros(len(p), int)}))

    summary = pd.DataFrame(summary)
    summary.to_parquet(PROCESSED / "cv_results_summary.parquet", index=False)
    TABLES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES / "e1_cv_results.csv", index=False)
    pd.concat(oof_rows, ignore_index=True).to_parquet(PROCESSED / "oof_predictions.parquet", index=False)
    pd.concat(test_rows, ignore_index=True).to_parquet(PROCESSED / "test_predictions.parquet", index=False)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted, MODELS_DIR / "tuned_pipelines.joblib")
    return summary


if __name__ == "__main__":
    run()
