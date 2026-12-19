"""Notebook 06: is the model useful for deciding who needs a blood test?

  decision_curve       net benefit of using the model vs testing everyone or no one (Vickers & Elkin, 2006)
  blood_test_triage    the model as a first step before a blood test: tests saved and cases missed per
                       100 people, at thresholds chosen on training data for 80 / 90 / 95% sensitivity

Net benefit at a threshold probability pt:  TP/n - FP/n * pt / (1 - pt).
pt is the risk at which a person would choose a blood test; the weight pt / (1 - pt) says how many
unnecessary tests one found case is worth. A model is useful where its curve is above both
"test everyone" and "test no one".
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.common import GREY, save_fig, save_table
from src.config import PROCESSED
from src.evaluation.plots import COLORS
from src.models.classifiers import MODEL_NAMES, SHORT


def net_benefit(y, p, pt) -> float:
    pred = p >= pt
    n = len(y)
    tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
    return tp / n - fp / n * pt / (1 - pt)


def _best_model() -> str:
    cv = pd.read_parquet(PROCESSED / "cv_results.parquet")
    return cv[cv.model.isin(MODEL_NAMES)].sort_values("cv_roc_auc", ascending=False).model.iloc[0]


def decision_curve(models=("Logistic Regression", "XGBoost", "Gradient Boosting", "Decision Tree")) -> pd.DataFrame:
    test = pd.read_parquet(PROCESSED / "test_predictions.parquet")
    pts = np.round(np.arange(0.02, 0.81, 0.01), 2)
    y = test[test.model == models[0]].y_true.to_numpy()
    prev = y.mean()
    rows = {"threshold_probability": pts, "Test everyone": prev - (1 - prev) * pts / (1 - pts),
            "Test no one": np.zeros_like(pts)}
    for m in models:
        g = test[test.model == m]
        rows[m] = [net_benefit(g.y_true.to_numpy(), g.y_proba.to_numpy(), pt) for pt in pts]
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(pts, t["Test everyone"], color=GREY, lw=1.5, label="Test everyone")
    ax.plot(pts, t["Test no one"], color="k", lw=1, label="Test no one")
    for m in models:
        ax.plot(pts, t[m], color=COLORS.get(m), lw=2, label=SHORT[m])
    ax.set(xlabel="Threshold probability (risk at which a blood test is ordered)", ylabel="Net benefit",
           ylim=(-0.05, prev + 0.03), title="Decision curve analysis (test set)")
    ax.legend()
    save_fig(fig, "f32_decision_curve.png")
    keep = t[t.threshold_probability.isin([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])]
    save_table(keep.round(4), "dca_net_benefit.csv")
    return keep.round(3)


def _threshold_for_sensitivity(y, p, target: float) -> float:
    """Highest threshold whose out-of-fold sensitivity is still >= target."""
    pos = np.sort(p[y == 1])
    k = int(np.floor((1 - target) * len(pos)))          # cases allowed below the threshold
    return float(pos[k])


def blood_test_triage(model: str | None = None, targets=(0.80, 0.90, 0.95)) -> pd.DataFrame:
    model = model or _best_model()
    oof = pd.read_parquet(PROCESSED / "oof_predictions.parquet").query("model == @model")
    test = pd.read_parquet(PROCESSED / "test_predictions.parquet").query("model == @model")
    y, p = test.y_true.to_numpy(), test.y_proba.to_numpy()
    n = len(y)
    rows = [{"strategy": "Test everyone", "threshold": 0.0, "blood_tests_per_100": 100.0, "tests_saved_per_100": 0.0,
             "mets_found_per_100": y.sum() / n * 100, "mets_missed_per_100": 0.0, "sensitivity": 1.0,
             "npv": np.nan}]
    for s in targets:
        tau = _threshold_for_sensitivity(oof.y_true.to_numpy(), oof.y_proba.to_numpy(), s)
        flag = p >= tau
        neg = ~flag
        rows.append({"strategy": f"{SHORT[model]}, {s:.0%} sensitivity target", "threshold": tau,
                     "blood_tests_per_100": flag.mean() * 100, "tests_saved_per_100": neg.mean() * 100,
                     "mets_found_per_100": (flag & (y == 1)).sum() / n * 100,
                     "mets_missed_per_100": (neg & (y == 1)).sum() / n * 100,
                     "sensitivity": (flag & (y == 1)).sum() / y.sum(),
                     "npv": (neg & (y == 0)).sum() / max(neg.sum(), 1)})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(t))
    ax.bar(x, t.mets_found_per_100, color="#2ca02c", label="MetS found")
    ax.bar(x, t.blood_tests_per_100 - t.mets_found_per_100, bottom=t.mets_found_per_100, color="#9cc3f0",
           label="tests in people without MetS")
    ax.bar(x, t.mets_missed_per_100, bottom=t.blood_tests_per_100, color="#d62728", label="MetS missed (no test)")
    for i, r in t.iterrows():
        ax.text(i, 101, f"{r.tests_saved_per_100:.0f} tests saved", ha="center", fontsize=8)
    ax.set_xticks(x, t.strategy, fontsize=8)
    ax.set(ylabel="Per 100 people", ylim=(0, 110), title="The model as a first step before a blood test (test set)")
    ax.legend(fontsize=8, loc="lower right")
    save_fig(fig, "f33_blood_test_triage.png")
    return save_table(t.round(3), "triage_blood_tests.csv")
