"""Checks on the final dataset, the pipeline and the saved results (run after src.pipeline.run_all)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DATASET, FEATURES, PROCESSED, SPLIT, TARGET
from src.models.pipeline import best_accuracy_threshold, build_pipeline, load_split
from src.models.classifiers import MODELS

pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="run python -m src.pipeline.data_stage first")


@pytest.fixture(scope="module")
def data():
    return pd.read_parquet(DATASET)


def test_dataset_shape_and_columns(data):
    assert len(data) == 3701
    assert list(data.columns) == [SPLIT, TARGET, "survey_cycle", "WTSAF2YR"] + FEATURES
    assert len(FEATURES) == 27
    assert data.index.is_unique


def test_split_is_stratified_and_disjoint(data):
    train, test = data[data[SPLIT] == "train"], data[data[SPLIT] == "test"]
    assert len(train) == 2960 and len(test) == 741
    assert not set(train.index) & set(test.index)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.01


def test_lab_values_are_not_features():
    for c in ["LBXTR", "LBDHDD", "LBXGLU", "criteria_sum", "c_trig", "c_hdl", "c_glu", "c_bp", "c_waist"]:
        assert c not in FEATURES


def test_waist_and_other_medicines_are_not_features():
    for c in ["waist_cm", "waist_to_height", "on_cholesterol_medication", "on_diabetes_medication"]:
        assert c not in FEATURES


def test_preprocessing_is_fitted_on_training_rows_only(data):
    X_train, X_test, y_train, _ = load_split(data)
    pipe = build_pipeline(MODELS["Logistic Regression"][0]).fit(X_train, y_train)
    imputer = pipe.named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    num = pipe.named_steps["prep"].transformers_[0][2]
    assert np.allclose(imputer.statistics_, X_train[num].median().to_numpy(), equal_nan=True)


def test_threshold_maximises_training_accuracy():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    t = best_accuracy_threshold(y, p)
    assert 0.4 < t <= 0.6


@pytest.mark.skipif(not (PROCESSED / "test_predictions.parquet").exists(), reason="run train_stage first")
def test_predictions_cover_the_whole_test_set(data):
    preds = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    test_ids = set(data.index[data[SPLIT] == "test"])
    for _, g in preds.groupby("model"):
        assert set(g.SEQN) == test_ids
        assert g.y_proba.between(0, 1).all()
