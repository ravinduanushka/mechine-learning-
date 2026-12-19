"""The eight classifiers of proposal Table 4, plus a majority-class lower bound.

Each model lives in its own folder under src/models/ (model.py = classifier and
fixed settings, grid.py = GridSearchCV grid, README.md = explanation and
results). This module gathers them into the dictionaries the rest of the
project uses, so pipeline.py, the stages, the experiments and the tests work
unchanged.

Models are returned unfitted; hyperparameter grid keys use the "clf__" prefix
because the classifier is the step named "clf" in the model pipeline.

Class imbalance (main analysis): "balanced" class weights for the models that
accept them (LR, SVM, DT, RF). LDA, k-NN, GB and GNB have no class_weight; the
decision threshold is tuned for F1 on out-of-fold training data for every
model, which handles the mild 55/45 imbalance. Experiment E3 compares no
handling, class weights and SMOTE for all eight.
"""

from __future__ import annotations

from sklearn.dummy import DummyClassifier

from src.models import (
    baseline,
    decision_tree,
    gradient_boosting,
    knn,
    lda,
    logistic_regression,
    naive_bayes,
    random_forest,
    svm,
)

RANDOM_STATE = 42

# One entry per model folder, in proposal Table 4 order.
MODEL_MODULES = [logistic_regression, lda, knn, svm, decision_tree, random_forest,
                 gradient_boosting, naive_bayes]
MODULE_BY_NAME = {m.NAME: m for m in MODEL_MODULES}

MODEL_NAMES = [m.NAME for m in MODEL_MODULES]
SHORT = {**{m.NAME: m.SHORT for m in MODEL_MODULES}, baseline.NAME: baseline.SHORT}
FAMILY = {m.NAME: m.FAMILY for m in MODEL_MODULES}
SUPPORTS_CLASS_WEIGHT = {m.NAME for m in MODEL_MODULES if m.SUPPORTS_CLASS_WEIGHT}


def get_models(class_weight: str | None = "balanced", random_state: int = RANDOM_STATE) -> dict:
    """{name: unfitted classifier}. class_weight=None turns weighting off everywhere."""
    return {m.NAME: m.get_model(class_weight=class_weight, random_state=random_state)
            for m in MODEL_MODULES}


def baseline_model() -> DummyClassifier:
    return baseline.get_model()


def get_param_grids() -> dict:
    """Hyperparameter grids (proposal Table 4, trimmed to keep runtime reasonable)."""
    return {m.NAME: m.PARAM_GRID for m in MODEL_MODULES}
