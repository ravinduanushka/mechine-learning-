"""Support Vector Machine: the unfitted classifier and its fixed (not tuned) settings.

See README.md in this folder for how the model works and why it was chosen.
"""

from __future__ import annotations

from sklearn.svm import SVC

NAME = "Support Vector Machine"
SHORT = "SVM"
FAMILY = "Kernel"
SUPPORTS_CLASS_WEIGHT = True


def get_model(class_weight: str | None = "balanced", random_state: int = 42):
    """Unfitted Support Vector Machine. class_weight=None turns class weighting off."""
    return SVC(class_weight=class_weight, random_state=random_state)
