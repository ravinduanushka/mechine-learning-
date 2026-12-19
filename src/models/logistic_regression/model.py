"""Logistic Regression: the unfitted classifier and its fixed (not tuned) settings.

See README.md in this folder for how the model works and why it was chosen.
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression

NAME = "Logistic Regression"
SHORT = "LR"
FAMILY = "Linear"
SUPPORTS_CLASS_WEIGHT = True


def get_model(class_weight: str | None = "balanced", random_state: int = 42):
    """Unfitted Logistic Regression. class_weight=None turns class weighting off."""
    return LogisticRegression(solver="saga", max_iter=5000, class_weight=class_weight,
                              random_state=random_state)
