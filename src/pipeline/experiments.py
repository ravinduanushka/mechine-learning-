"""Experiments E2-E6 (proposal Table 5) and model interpretation.

All experiments use the TRAINING split with 5-fold CV, except E4 / E5 which
report test-set (or other-cycle) scores, and permutation importance which is
measured on the test set as planned in proposal 4.8.

Run:  python -m src.pipeline.experiments
"""

from __future__ import annotations

import ast
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_validate

from src.features.feature_sets import ABLATION_GROUPS, SETB_HIST, SETB_PROFILE, columns_for
from src.models.classifiers import MODEL_NAMES, RANDOM_STATE, SUPPORTS_CLASS_WEIGHT, get_models, get_param_grids
from src.models.pipeline import (PROCESSED, ROOT, build_pipeline, cv_splitter, feature_names, load_dataset,
                                 load_split, with_probabilities)

TABLES = ROOT / "reports" / "tables"
SET = "Set B"
TOP_K = 15


# ------------------------------------------------------------ helpers ----
def tuned_params(feature_set: str = SET) -> dict:
    s = pd.read_parquet(PROCESSED / "cv_results_summary.parquet")
    s = s[s.feature_set == feature_set]
    return {r.model: ast.literal_eval(r.best_params) for r in s.itertuples()}


def top_models(n: int = 3, feature_set: str = SET) -> list[str]:
    s = pd.read_parquet(PROCESSED / "cv_results_summary.parquet")
    return list(s[s.feature_set == feature_set].sort_values("cv_roc_auc_mean", ascending=False).model.head(n))


def tuned_pipeline(model: str, params: dict, class_weight="balanced", selector=None, sampler=None,
                   feature_set: str = SET, drop_columns=()):
    clf = get_models(class_weight)[model].set_params(**params)
    return build_pipeline(feature_set, clf, selector=selector, sampler=sampler, drop_columns=drop_columns)


# --------------------------------------------------------- E2 selectors ----
class CorrMIFilter(BaseEstimator, TransformerMixin):
    """Filter method: drop one of each |r| > threshold pair, keep the top-k by mutual information."""

    def __init__(self, threshold: float = 0.9, k: int = TOP_K, random_state: int = RANDOM_STATE):
        self.threshold, self.k, self.random_state = threshold, k, random_state

    def fit(self, X, y):
        X = pd.DataFrame(X)
        corr = X.corr().abs().to_numpy()
        keep = []
        for j in range(X.shape[1]):
            if all(corr[j, i] <= self.threshold for i in keep):
                keep.append(j)
        mi = mutual_info_classif(X.iloc[:, keep], y, random_state=self.random_state)
        order = np.argsort(mi)[::-1][: self.k]
        self.support_ = np.zeros(X.shape[1], bool)
        self.support_[np.array(keep)[order]] = True
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def transform(self, X):
        return pd.DataFrame(X).loc[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.support_]


def selectors() -> dict:
    lr = LogisticRegression(max_iter=5000, class_weight="balanced")
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                random_state=RANDOM_STATE, n_jobs=1)
    return {
        "None (all features)": None,
        "Filter: |r|>0.9 + mutual information top-15": CorrMIFilter(),
        "Wrapper: RFE (logistic regression), 15": RFE(lr, n_features_to_select=TOP_K, step=1),
        "Wrapper: RFE (random forest), 15": RFE(rf, n_features_to_select=TOP_K, step=3),
        "Embedded: L1 logistic regression": SelectFromModel(
            LogisticRegression(solver="saga", l1_ratio=1.0, C=0.05, max_iter=5000,
                               class_weight="balanced", random_state=RANDOM_STATE)),
    }


def e2_feature_selection(models=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, _, y, _ = load_split(SET)
    params = tuned_params()
    models = models or top_models(3)
    rows, freq = [], {}
    for sel_name, sel in selectors().items():
        for m in models:
            pipe = tuned_pipeline(m, params[m], selector=sel)
            cv = cross_validate(pipe, X, y, cv=cv_splitter(), scoring=["roc_auc", "average_precision"],
                                return_estimator=True, n_jobs=-1)
            chosen = [feature_names(est) for est in cv["estimator"]]
            sets_ = [set(c) for c in chosen]
            jac = np.mean([len(a & b) / len(a | b) for i, a in enumerate(sets_) for b in sets_[i + 1:]])
            rows.append({"selection": sel_name, "model": m, "cv_roc_auc": cv["test_roc_auc"].mean(),
                         "cv_roc_auc_std": cv["test_roc_auc"].std(),
                         "cv_pr_auc": cv["test_average_precision"].mean(),
                         "n_features": np.mean([len(c) for c in chosen]), "jaccard_stability": jac})
            if sel is not None:
                counts = pd.Series([f for c in chosen for f in c]).value_counts() / len(chosen)
                freq[(sel_name, m)] = counts
            print(f"E2 {sel_name:45s} {m:25s} AUC {rows[-1]['cv_roc_auc']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    stab = pd.DataFrame(freq).fillna(0.0)
    stab.columns = [f"{s} | {m}" for s, m in stab.columns]
    # per-method frequency averaged over models
    by_method = pd.DataFrame({s: stab[[c for c in stab.columns if c.startswith(s + " |")]].mean(axis=1)
                              for s in {c.split(" | ")[0] for c in stab.columns}}).fillna(0.0)
    by_method["mean_over_methods"] = by_method.mean(axis=1)
    by_method = by_method.sort_values("mean_over_methods", ascending=False)
    res.to_csv(TABLES / "e2_feature_selection.csv", index=False)
    by_method.to_csv(TABLES / "e2_selection_stability.csv")
    return res, by_method


# ---------------------------------------------------------- E3 imbalance ----
def e3_imbalance() -> pd.DataFrame:
    X, _, y, _ = load_split(SET)
    params = tuned_params()
    scoring = ["roc_auc", "average_precision", "recall", "precision", "f1", "balanced_accuracy"]
    rows = []
    for m in MODEL_NAMES:
        for strategy in ["None", "Class weights", "SMOTE"]:
            if strategy == "Class weights" and m not in SUPPORTS_CLASS_WEIGHT:
                continue
            pipe = tuned_pipeline(m, params[m], class_weight="balanced" if strategy == "Class weights" else None,
                                  sampler="smote" if strategy == "SMOTE" else None)
            cv = cross_validate(pipe, X, y, cv=cv_splitter(), scoring=scoring, n_jobs=-1)
            rows.append({"model": m, "strategy": strategy,
                         **{k: cv[f"test_{k}"].mean() for k in scoring}})
            print(f"E3 {m:30s} {strategy:14s} recall {rows[-1]['recall']:.3f} F1 {rows[-1]['f1']:.3f}", flush=True)
    res = pd.DataFrame(rows).rename(columns={"average_precision": "pr_auc"})
    res.to_csv(TABLES / "e3_class_imbalance.csv", index=False)
    return res


# ------------------------------------------------------- E4 survey weights ----
def _scores(y, p, w=None) -> dict:
    return {"roc_auc": roc_auc_score(y, p, sample_weight=w),
            "pr_auc": average_precision_score(y, p, sample_weight=w),
            "brier": brier_score_loss(y, p, sample_weight=w)}


def survey_weights(index) -> pd.Series:
    w = load_dataset().loc[index, "WTSAF2YR"] / 2          # two cycles combined
    return w / w.mean()


def e4_survey_weights() -> pd.DataFrame:
    X, Xt, y, yt = load_split(SET)
    params = tuned_params()
    w_tr, w_te = survey_weights(X.index), survey_weights(Xt.index)
    rows = []
    for m in MODEL_NAMES:
        if m in ("Linear Discriminant Analysis", "k-Nearest Neighbours"):
            continue                                       # no sample_weight support
        for training, w in [("unweighted", None), ("survey-weighted", w_tr)]:
            pipe = with_probabilities(tuned_pipeline(m, params[m]))
            fit_kw = {} if w is None else {"clf__sample_weight": w.to_numpy()}
            p = pipe.fit(X, y, **fit_kw).predict_proba(Xt)[:, 1]
            for evaluation, we in [("unweighted", None), ("survey-weighted", w_te)]:
                rows.append({"model": m, "training": training, "test_evaluation": evaluation,
                             **_scores(yt, p, None if we is None else we.to_numpy())})
        print(f"E4 {m} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "e4_survey_weights.csv", index=False)
    return res


# ------------------------------------------------------- E5 cross-cycle ----
def e5_cross_cycle() -> pd.DataFrame:
    data = load_dataset()
    cols = [c for g in columns_for(SET).values() for c in g]
    y_all = data["metabolic_syndrome_target"].astype(int)
    rows = []
    for m in MODEL_NAMES:
        for tr_c, te_c, label in [(0, 1, "2011-12 → 2013-14"), (1, 0, "2013-14 → 2011-12")]:
            tr, te = data.cycle_2013_2014 == tr_c, data.cycle_2013_2014 == te_c
            pipe = build_pipeline(SET, get_models()[m], drop_columns=["cycle_2013_2014"])
            search = GridSearchCV(pipe, get_param_grids()[m], scoring="roc_auc", cv=cv_splitter(),
                                  n_jobs=-1).fit(data.loc[tr, cols], y_all[tr])
            final = with_probabilities(search.best_estimator_).fit(data.loc[tr, cols], y_all[tr])
            p = final.predict_proba(data.loc[te, cols])[:, 1]
            rows.append({"model": m, "direction": label, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                         "cv_auc_train_cycle": search.best_score_, **_scores(y_all[te], p)})
        print(f"E5 {m} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "e5_cross_cycle.csv", index=False)
    return res


# ----------------------------------------------------------- E6 ablation ----
def e6_ablation(models=None) -> pd.DataFrame:
    X, _, y, _ = load_split(SET)
    params = tuned_params()
    models = models or top_models(3)
    rows = []
    for m in models:
        def cv_auc(drop=()):
            s = cross_validate(tuned_pipeline(m, params[m], drop_columns=drop), X, y, cv=cv_splitter(),
                               scoring="roc_auc", n_jobs=-1)["test_score"]
            return s.mean(), s.std()
        full, sd = cv_auc()
        rows.append({"model": m, "removed_group": "(none: full Set B)", "cv_roc_auc": full, "cv_std": sd,
                     "delta_auc": 0.0})
        for g, spec in ABLATION_GROUPS.items():
            drop = [c for cols in spec.values() for c in cols]
            mean, sd = cv_auc(drop)
            rows.append({"model": m, "removed_group": g, "cv_roc_auc": mean, "cv_std": sd,
                         "delta_auc": mean - full})
        print(f"E6 {m} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "e6_feature_group_ablation.csv", index=False)
    return res


# ------------------------------------------------------- interpretation ----
def grouped_permutation_importance(pipe, Xt, yt, n_repeats: int = 20) -> pd.DataFrame:
    """Drop in test ROC-AUC when a raw feature (or block of auxiliary columns) is shuffled."""
    groups = {c: [c] for c in Xt.columns if c not in SETB_HIST and c not in SETB_PROFILE}
    if set(SETB_HIST) <= set(Xt.columns):
        groups["intensity tertiles (min low/mod/high)"] = SETB_HIST
    if set(SETB_PROFILE) <= set(Xt.columns):
        groups["24-h profile (PCA + k-means)"] = SETB_PROFILE
    rng = np.random.default_rng(RANDOM_STATE)
    base = roc_auc_score(yt, pipe.predict_proba(Xt)[:, 1])
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = Xt.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xt[cols].to_numpy()[perm]
            drops.append(base - roc_auc_score(yt, pipe.predict_proba(Xp)[:, 1]))
        rows.append({"feature": name, "importance_mean": np.mean(drops), "importance_std": np.std(drops)})
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False, ignore_index=True)


def interpretation() -> dict:
    _, Xt, _, yt = load_split(SET)
    pipes = joblib.load(ROOT / "models" / "tuned_pipelines.joblib")[SET]
    lr = pipes["Logistic Regression"]
    names = feature_names(lr)
    coef = lr.named_steps["clf"].coef_.ravel()
    odds = (pd.DataFrame({"feature": names, "coefficient": coef, "odds_ratio": np.exp(coef)})
            .assign(a=lambda d: d.coefficient.abs()).sort_values("a", ascending=False).drop(columns="a"))
    out = {"lr_odds_ratios": odds}
    for m, key in [("Random Forest", "rf_importance"), ("Gradient Boosting", "gb_importance")]:
        est = pipes[m]
        out[key] = (pd.DataFrame({"feature": feature_names(est),
                                  "importance": est.named_steps["clf"].feature_importances_})
                    .sort_values("importance", ascending=False, ignore_index=True))
    best = top_models(1)[0]
    out["permutation"] = grouped_permutation_importance(pipes[best], Xt, yt)
    out["permutation"].insert(0, "model", best)
    for k, df in out.items():
        df.to_csv(TABLES / f"importance_{k}.csv", index=False)
    return out


def run():
    TABLES.mkdir(parents=True, exist_ok=True)
    t = time.time()
    for name, fn in [("E2", e2_feature_selection), ("E3", e3_imbalance), ("E4", e4_survey_weights),
                     ("E5", e5_cross_cycle), ("E6", e6_ablation), ("interpretation", interpretation)]:
        t0 = time.time()
        fn()
        print(f"== {name} finished in {time.time() - t0:.0f}s", flush=True)
    print(f"all experiments: {time.time() - t:.0f}s")


if __name__ == "__main__":
    run()
