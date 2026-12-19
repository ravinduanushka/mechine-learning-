"""Leakage-safe model pipeline (proposal Figure 3).

    impute -> scale / one-hot -> [intensity tertiles, PCA + k-means] -> [feature selection]
           -> [SMOTE] -> classifier

Every data-dependent step sits inside one imbalanced-learn Pipeline, so in each
cross-validation fold it is fitted on the four training folds only, and the
held-out test set is used once at the very end.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.feature_sets import NON_FEATURES, SPLIT, TARGET, columns_for
from src.features.transformers import ActivityPhenotypes, IntensityTertiles
from src.models.classifiers import RANDOM_STATE, get_models, get_param_grids

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
DATASET = PROCESSED / "analysis_dataset.parquet"
CONFIG = PROCESSED / "pipeline_config.json"
N_SPLITS = 5


def cv_splitter(n_splits: int = N_SPLITS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def n_clusters() -> int:
    return json.loads(CONFIG.read_text())["n_clusters"] if CONFIG.exists() else 2


# ----------------------------------------------------------------- data ----
def load_dataset() -> pd.DataFrame:
    data = pd.read_parquet(DATASET)
    for name in ("extra_features", "lifestyle_features"):          # new features for Set C and Set D
        path = PROCESSED / f"{name}.parquet"
        if path.exists():
            data = data.join(pd.read_parquet(path))
    return data


def load_split(feature_set: str, data: pd.DataFrame | None = None):
    """X_train, X_test, y_train, y_test with the raw columns this set needs."""
    data = load_dataset() if data is None else data
    cols = [c for group in columns_for(feature_set).values() for c in group]
    train, test = data[data[SPLIT] == "train"], data[data[SPLIT] == "test"]
    return train[cols], test[cols], train[TARGET].astype(int), test[TARGET].astype(int)


# ------------------------------------------------------------ pipeline ----
def build_preprocessor(feature_set: str, drop_columns=(), k: int | None = None) -> ColumnTransformer:
    """Column-wise preprocessing for one feature set (optionally minus some columns)."""
    spec = {g: [c for c in cols if c not in set(drop_columns)] for g, cols in columns_for(feature_set).items()}
    num = SkPipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = SkPipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))])
    parts = []
    if spec["numeric"]:
        parts.append(("num", num, spec["numeric"]))
    if spec["binary"]:
        parts.append(("bin", "passthrough", spec["binary"]))
    if spec["categorical"]:
        parts.append(("cat", cat, spec["categorical"]))
    if spec["hist"]:
        parts.append(("tert", SkPipeline([("tertiles", IntensityTertiles()), ("scale", StandardScaler())]),
                      spec["hist"]))
    if spec["profile"]:
        parts.append(("pheno", SkPipeline([("phenotypes", ActivityPhenotypes(n_clusters=k or n_clusters(),
                                                                             random_state=RANDOM_STATE)),
                                           ("scale", StandardScaler())]), spec["profile"]))
    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def build_pipeline(feature_set: str, classifier, selector=None, sampler: str | None = None,
                   drop_columns=()) -> Pipeline:
    steps = [("prep", build_preprocessor(feature_set, drop_columns))]
    if selector is not None:
        steps.append(("select", clone(selector)))
    if sampler == "smote":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("clf", clone(classifier)))
    return Pipeline(steps)


# --------------------------------------------------------------- tuning ----
def tune(feature_set: str, model_name: str, X, y, class_weight="balanced", sampler=None,
         n_jobs: int = -1) -> GridSearchCV:
    """Grid search (proposal eq. 6): maximise mean 5-fold CV ROC-AUC on training data."""
    pipe = build_pipeline(feature_set, get_models(class_weight)[model_name], sampler=sampler)
    search = GridSearchCV(pipe, get_param_grids()[model_name], scoring="roc_auc", cv=cv_splitter(),
                          n_jobs=n_jobs, refit=True, error_score="raise")
    return search.fit(X, y)


def with_probabilities(pipe: Pipeline) -> Pipeline:
    """Unfitted copy of the pipeline whose classifier has predict_proba.

    SVC gives only decision scores. Its probability=True option is deprecated in
    scikit-learn 1.9, so the SVC is wrapped in CalibratedClassifierCV
    (sigmoid = Platt scaling, ensemble=False: one SVC refitted on all rows).
    """
    pipe = clone(pipe)
    clf = pipe.named_steps["clf"]
    if isinstance(clf, SVC):
        pipe.steps[-1] = ("clf", CalibratedClassifierCV(clf, method="sigmoid", cv=5, ensemble=False))
    return pipe


def oof_proba(pipe: Pipeline, X, y, n_jobs: int = -1) -> np.ndarray:
    """Out-of-fold P(y = 1) on the training data (used only to choose the threshold)."""
    return cross_val_predict(with_probabilities(pipe), X, y, cv=cv_splitter(),
                             method="predict_proba", n_jobs=n_jobs)[:, 1]


def best_f1_threshold(y_true, proba) -> float:
    """tau maximising F1 on out-of-fold training probabilities (proposal 4.8)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def feature_names(fitted_pipe: Pipeline) -> list[str]:
    """Names of the model-input features after preprocessing (and selection)."""
    names = list(fitted_pipe.named_steps["prep"].get_feature_names_out())
    if "select" in fitted_pipe.named_steps:
        names = list(fitted_pipe.named_steps["select"].get_feature_names_out(names))
    return names
