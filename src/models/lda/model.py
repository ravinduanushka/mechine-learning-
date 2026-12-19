"""Linear Discriminant Analysis: the unfitted classifier and its fixed (not tuned) settings.

See README.md in this folder for how the model works and why it was chosen.
"""

from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

NAME = "Linear Discriminant Analysis"
SHORT = "LDA"
FAMILY = "Linear (generative)"
SUPPORTS_CLASS_WEIGHT = False


def get_model(class_weight: str | None = "balanced", random_state: int = 42):
    """Unfitted Linear Discriminant Analysis. class_weight is ignored (not supported)."""
    # This model has no class_weight option; the argument is accepted so every model
    # folder has the same interface.
    del random_state  # deterministic model
    return LinearDiscriminantAnalysis(solver="lsqr")
