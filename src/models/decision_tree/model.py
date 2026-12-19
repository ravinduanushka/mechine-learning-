"""Decision Tree: the unfitted classifier and its fixed (not tuned) settings.

See README.md in this folder for how the model works and why it was chosen.
"""

from __future__ import annotations

from sklearn.tree import DecisionTreeClassifier

NAME = "Decision Tree"
SHORT = "DT"
FAMILY = "Tree"
SUPPORTS_CLASS_WEIGHT = True


def get_model(class_weight: str | None = "balanced", random_state: int = 42):
    """Unfitted Decision Tree. class_weight=None turns class weighting off."""
    return DecisionTreeClassifier(class_weight=class_weight, random_state=random_state)
