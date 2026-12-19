"""Random Forest: the unfitted classifier and its fixed (not tuned) settings.

See README.md in this folder for how the model works and why it was chosen.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

NAME = "Random Forest"
SHORT = "RF"
FAMILY = "Ensemble (bagging)"
SUPPORTS_CLASS_WEIGHT = True


def get_model(class_weight: str | None = "balanced", random_state: int = 42):
    """Unfitted Random Forest. class_weight=None turns class weighting off."""
    return RandomForestClassifier(n_estimators=300, class_weight=class_weight, n_jobs=1,
                                  random_state=random_state)
