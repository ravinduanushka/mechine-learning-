"""Leakage-safe model pipeline: every preprocessing step is fitted inside each CV fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.config import CATEGORICAL, DATASET, FEATURES, N_SPLITS, NUMERIC, RANDOM_STATE, SPLIT, TARGET
from src.models.classifiers import MODELS


def load_split(data: pd.DataFrame | None = None):
    """X_train, X_test, y_train, y_test."""
    data = pd.read_parquet(DATASET) if data is None else data
    train, test = data[data[SPLIT] == "train"], data[data[SPLIT] == "test"]
    return train[FEATURES], test[FEATURES], train[TARGET].astype(int), test[TARGET].astype(int)


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))])
    ct = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)], remainder="drop",
                           verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def build_pipeline(classifier) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("clf", clone(classifier))])


def tune(model_name: str, X, y, n_jobs: int = -1) -> GridSearchCV:
    """Grid search maximising mean 5-fold CV ROC-AUC on the training data."""
    clf, grid = MODELS[model_name]
    search = GridSearchCV(build_pipeline(clf), grid, scoring="roc_auc", cv=cv_splitter(), n_jobs=n_jobs,
                          refit=True, return_train_score=True, error_score="raise")
    return search.fit(X, y)


def with_probabilities(pipe: Pipeline) -> Pipeline:
    """Unfitted copy whose classifier has predict_proba (SVC is wrapped in Platt scaling)."""
    pipe = clone(pipe)
    if isinstance(pipe.named_steps["clf"], SVC):
        pipe.steps[-1] = ("clf", CalibratedClassifierCV(pipe.named_steps["clf"], method="sigmoid", cv=5,
                                                        ensemble=False))
    return pipe


def oof_proba(pipe: Pipeline, X, y, n_jobs: int = -1) -> np.ndarray:
    """Out-of-fold P(y = 1) on the training data (used only to choose the threshold)."""
    return cross_val_predict(with_probabilities(pipe), X, y, cv=cv_splitter(), method="predict_proba",
                             n_jobs=n_jobs)[:, 1]


def best_accuracy_threshold(y_true, proba) -> float:
    """tau with the highest accuracy on out-of-fold training probabilities."""
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    return float(grid[np.argmax([accuracy_score(y_true, proba >= t) for t in grid])])


def best_f1_threshold(y_true, proba) -> float:
    """tau with the highest F1 on out-of-fold training probabilities."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def feature_names(fitted_pipe: Pipeline) -> list[str]:
    return list(fitted_pipe.named_steps["prep"].get_feature_names_out())
