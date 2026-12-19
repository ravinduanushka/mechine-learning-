"""Stage 2: tune the eight classifiers (plus a majority baseline) on the training set.

For each model:
  * GridSearchCV, stratified 5-fold, scoring = ROC-AUC (training data only)
  * out-of-fold training probabilities -> decision threshold with the best accuracy
    (and the best-F1 threshold, reported for comparison)
  * the refitted model predicts the test set once

Outputs
  models/final_models.joblib               fitted pipelines (with predict_proba)
  data/processed/cv_results.parquet        CV scores, best settings, thresholds
  data/processed/oof_predictions.parquet   training out-of-fold probabilities
  data/processed/test_predictions.parquet  test probabilities
  reports/tables/cv_results.csv

Run:  python -m src.pipeline.train_stage
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROCESSED, TABLES
from src.models.classifiers import MODEL_NAMES, baseline_model
from src.models.pipeline import (best_accuracy_threshold, best_f1_threshold, build_pipeline, load_split, oof_proba,
                                 tune, with_probabilities)


def run(models=MODEL_NAMES) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = load_split()
    rows, oof, test, fitted = [], [], [], {}

    def record(name, pipe, cv_mean, cv_std, train_auc, params, seconds):
        p_oof = oof_proba(pipe, X_train, y_train)
        final = with_probabilities(pipe).fit(X_train, y_train)
        p_test = final.predict_proba(X_test)[:, 1]
        fitted[name] = final
        rows.append({"model": name, "cv_roc_auc": cv_mean, "cv_roc_auc_std": cv_std, "train_roc_auc": train_auc,
                     "threshold_accuracy": best_accuracy_threshold(y_train, p_oof),
                     "threshold_f1": best_f1_threshold(y_train, p_oof),
                     "best_params": params, "tuning_seconds": round(seconds, 1)})
        oof.append(pd.DataFrame({"model": name, "SEQN": X_train.index, "y_true": y_train.values, "y_proba": p_oof}))
        test.append(pd.DataFrame({"model": name, "SEQN": X_test.index, "y_true": y_test.values, "y_proba": p_test}))
        r = rows[-1]
        print(f"{name:30s} CV AUC {cv_mean:.3f} ± {cv_std:.3f}  tau_acc={r['threshold_accuracy']:.3f}  "
              f"({seconds:.0f}s)", flush=True)

    for name in models:
        t0 = time.time()
        s = tune(name, X_train, y_train)
        i = s.best_index_
        record(name, s.best_estimator_, s.best_score_, s.cv_results_["std_test_score"][i],
               s.cv_results_["mean_train_score"][i], repr(s.best_params_), time.time() - t0)
    record("Majority baseline", build_pipeline(baseline_model()), 0.5, 0.0, 0.5, "{}", 0.0)

    summary = pd.DataFrame(rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(PROCESSED / "cv_results.parquet", index=False)
    pd.concat(oof).to_parquet(PROCESSED / "oof_predictions.parquet", index=False)
    pd.concat(test).to_parquet(PROCESSED / "test_predictions.parquet", index=False)
    TABLES.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(TABLES / "cv_results.csv", index=False)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted, MODELS_DIR / "final_models.joblib")
    return summary


if __name__ == "__main__":
    run()
