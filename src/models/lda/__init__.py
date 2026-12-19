"""Linear Discriminant Analysis (LDA)."""

from .model import FAMILY, NAME, SHORT, SUPPORTS_CLASS_WEIGHT, get_model
from .grid import PARAM_GRID, VALIDATION_CURVE

__all__ = ["NAME", "SHORT", "FAMILY", "SUPPORTS_CLASS_WEIGHT", "get_model", "PARAM_GRID", "VALIDATION_CURVE"]
