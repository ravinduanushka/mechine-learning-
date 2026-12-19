"""Gradient Boosting: the unfitted classifier and its fixed (not tuned) settings.

See README.md in this folder for how the model works and why it was chosen.
"""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier

NAME = "Gradient Boosting"
SHORT = "GB"
FAMILY = "Ensemble (boosting)"
SUPPORTS_CLASS_WEIGHT = False


def get_model(class_weight: str | None = "balanced", random_state: int = 42):
    """Unfitted Gradient Boosting. class_weight is ignored (not supported)."""
    # This model has no class_weight option; the argument is accepted so every model
    # folder has the same interface.
    return GradientBoostingClassifier(random_state=random_state)
