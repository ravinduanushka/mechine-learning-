"""Shared helpers for the analysis modules (notebooks 01-06)."""

from __future__ import annotations

import ast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATASET, FIGURES, PROCESSED, TABLES
from src.models.classifiers import MODELS
from src.models.pipeline import build_pipeline

BLUE, ORANGE, GREY, RED, GREEN = "#2a6fdb", "#e08a1e", "#7f7f7f", "#d62728", "#2ca02c"


def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATASET)


def save_fig(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> pd.DataFrame:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / name, index=index)
    return df


def tuned_params() -> dict:
    """Best GridSearchCV settings saved by the training stage."""
    cv = pd.read_parquet(PROCESSED / "cv_results.parquet")
    cv = cv[cv.model.isin(MODELS)]
    return {r.model: ast.literal_eval(r.best_params) for r in cv.itertuples()}


def tuned_pipeline(model: str, params: dict | None = None, **clf_overrides):
    """Unfitted pipeline with the tuned settings (optionally overriding classifier settings)."""
    pipe = build_pipeline(MODELS[model][0]).set_params(**(params if params is not None else tuned_params()[model]))
    if clf_overrides:
        pipe.named_steps["clf"].set_params(**clf_overrides)
    return pipe
