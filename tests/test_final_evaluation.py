"""Tests for the threshold rules of the final evaluation (E12-E14)."""

import numpy as np
from sklearn.metrics import roc_curve

from src.pipeline.final_evaluation import RULES, choose_thresholds, youden_threshold


def test_youden_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    tau = youden_threshold(y, p)
    assert 0.3 < tau <= 0.7
    assert ((p >= tau) == y).all()          # this threshold classifies everyone correctly


def test_youden_maximises_tpr_minus_fpr():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, 500), 0, 1)
    tau = youden_threshold(y, p)
    fpr, tpr, th = roc_curve(y, p)
    best = (tpr - fpr)[np.isfinite(th)].max()
    pred = p >= tau
    j = pred[y == 1].mean() - pred[y == 0].mean()
    assert np.isclose(j, best)
    assert np.isfinite(tau)


def test_both_rules_returned():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    out = choose_thresholds(y, p)
    assert list(out) == RULES
    assert all(0 <= v <= 1 for v in out.values())
