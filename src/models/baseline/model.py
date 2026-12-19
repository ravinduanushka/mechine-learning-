"""Majority-class baseline: always predicts the training prevalence (no learning, no tuning)."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier

NAME = "Majority class"
SHORT = "Baseline"


def get_model() -> DummyClassifier:
    """P(at risk) = training prevalence for everyone, so ROC-AUC = 0.5."""
    return DummyClassifier(strategy="prior")
