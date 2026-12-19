"""Notebook 06: SHAP explanations of the best linear model and of XGBoost (test set).

  shap_analysis    mean |SHAP| per feature and per feature group (LR and XGBoost), a beeswarm plot
                   for XGBoost, and one person's prediction explained (waterfall)

SHAP (SHapley Additive exPlanations) splits each prediction into one contribution per feature, in
log-odds. Contributions add up to the prediction, so they explain single people as well as the model.
LR uses the exact linear explainer; XGBoost uses the exact tree explainer.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.analysis.common import BLUE, ORANGE, save_fig, save_table
from src.config import CATEGORICAL, FEATURE_GROUPS, MODELS_DIR
from src.models.pipeline import feature_names, load_split


def _raw_column(name: str) -> str:
    """Model-input name -> raw column (one-hot columns such as 'race_3.0' -> 'race')."""
    for c in CATEGORICAL:
        if name.startswith(c + "_"):
            return c
    return name


def _shap_values(pipe, X_background, X_explain):
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    names = feature_names(pipe)
    bg = pd.DataFrame(np.asarray(prep.transform(X_background), dtype=float), columns=names)
    Xt = pd.DataFrame(np.asarray(prep.transform(X_explain), dtype=float), columns=names, index=X_explain.index)
    if type(clf).__name__ == "XGBClassifier":
        explainer = shap.TreeExplainer(clf)
    else:
        explainer = shap.LinearExplainer(clf, bg)
    return explainer(Xt), Xt


def shap_analysis(person_rank: float = 0.5) -> pd.DataFrame:
    fitted = joblib.load(MODELS_DIR / "final_models.joblib")
    X_train, X_test, y_train, y_test = load_split()
    out = {}
    for m in ["Logistic Regression", "XGBoost"]:
        ex, Xt = _shap_values(fitted[m], X_train, X_test)
        # show original values (e.g. age in years) instead of standardised ones; one-hot columns stay 0 / 1
        raw = X_test.reindex(columns=Xt.columns)
        ex.data = np.where(raw.notna(), raw.to_numpy(dtype=float, na_value=np.nan), Xt.to_numpy())
        out[m] = (ex, Xt)

    # mean |SHAP| per model input, then summed to raw columns and feature groups
    rows = []
    for m, (ex, Xt) in out.items():
        s = pd.Series(np.abs(ex.values).mean(0), index=Xt.columns)
        rows.append(s.groupby(_raw_column).sum().rename(m))
    feat = pd.concat(rows, axis=1).fillna(0)
    group_of = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    feat.insert(0, "group", [group_of.get(c, "") for c in feat.index])
    feat = feat.sort_values("XGBoost", ascending=False)
    grp = feat.groupby("group")[["Logistic Regression", "XGBoost"]].sum()
    grp = (grp / grp.sum() * 100).sort_values("XGBoost", ascending=False).round(1)
    save_table(grp.add_suffix(" share_%"), "shap_group_importance.csv", index=True)

    # f29: XGBoost beeswarm (direction and size of each feature's effect)
    ex, Xt = out["XGBoost"]
    plt.figure()
    shap.plots.beeswarm(ex, max_display=15, show=False)
    fig = plt.gcf(); fig.set_size_inches(9, 6.5)
    fig.suptitle("SHAP values, XGBoost (test set): red = high feature value, right = higher MetS risk", fontsize=10)
    save_fig(fig, "f29_shap_beeswarm_xgboost.png")

    # f30: LR vs XGBoost, mean |SHAP| by feature group
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(grp))
    ax.barh(y - 0.2, grp["Logistic Regression"], 0.4, color=BLUE, label="Logistic Regression")
    ax.barh(y + 0.2, grp["XGBoost"], 0.4, color=ORANGE, label="XGBoost")
    ax.set_yticks(y, grp.index); ax.invert_yaxis()
    ax.set(xlabel="Share of mean |SHAP| (%)", title="What the models rely on (SHAP, test set)")
    ax.legend()
    save_fig(fig, "f30_shap_group_importance.png")

    # f31: one person explained: the MetS case at the median predicted risk among correctly found cases
    p = fitted["XGBoost"].predict_proba(X_test)[:, 1]
    found = np.where((y_test.to_numpy() == 1) & (p >= 0.5))[0]
    i = found[np.argsort(p[found])][int(person_rank * (len(found) - 1))]
    plt.figure()
    shap.plots.waterfall(ex[i], max_display=12, show=False)
    fig = plt.gcf(); fig.set_size_inches(9, 6)
    fig.suptitle(f"One test participant with MetS, XGBoost risk {p[i]:.2f}: why the model flagged them", fontsize=10)
    save_fig(fig, "f31_shap_one_person.png")

    return save_table(feat.round(4), "shap_feature_importance.csv", index=True)
