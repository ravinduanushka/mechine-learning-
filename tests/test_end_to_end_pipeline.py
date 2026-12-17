"""Tests for the rebuilt end-to-end pipeline (labels, minute features, transformers, pipeline)."""

import numpy as np
import pandas as pd
import pytest

from src.data.labels import compute_metabolic_syndrome_target
from src.features import minute_features as mf
from src.features.feature_sets import FEATURE_SETS, all_columns, columns_for
from src.features.transformers import ActivityPhenotypes, IntensityTertiles


# ------------------------------------------------------------------ labels ----
def _person(**kw):
    base = dict(SEQN=1, RIAGENDR=1, BMXWAIST=90.0, LBXTR=100.0, LBDHDD=55.0,
                BPXSY1=120.0, BPXSY2=118.0, BPXDI1=70.0, BPXDI2=72.0, LBXGLU=90.0,
                BPQ050A=np.nan, BPQ100D=np.nan, DIQ050=2.0, DIQ070=np.nan)
    base.update(kw)
    return base


def test_label_counts_three_components():
    df = pd.DataFrame([_person(BMXWAIST=110, LBXTR=200, LBXGLU=105)])
    out = compute_metabolic_syndrome_target(df)
    assert out.criteria_sum.iloc[0] == 3 and out.metabolic_syndrome_target.iloc[0] == 1


def test_label_two_components_is_negative():
    out = compute_metabolic_syndrome_target(pd.DataFrame([_person(BMXWAIST=110, LBXTR=200)]))
    assert out.metabolic_syndrome_target.iloc[0] == 0


def test_male_waist_threshold_is_inclusive():
    out = compute_metabolic_syndrome_target(pd.DataFrame([_person(BMXWAIST=102.0)]))
    assert out.c_waist.iloc[0] == 1


def test_female_hdl_threshold():
    out = compute_metabolic_syndrome_target(pd.DataFrame([_person(RIAGENDR=2, LBDHDD=45.0)]))
    assert out.c_hdl.iloc[0] == 1


def test_missing_measurement_makes_label_unknown_not_normal():
    out = compute_metabolic_syndrome_target(pd.DataFrame([_person(LBXGLU=np.nan)]))
    assert not out.label_complete.iloc[0]
    assert np.isnan(out.metabolic_syndrome_target.iloc[0])


def test_medication_overrides_missing_measurement():
    out = compute_metabolic_syndrome_target(pd.DataFrame([_person(LBXGLU=np.nan, DIQ070=1.0)]))
    assert out.c_glu.iloc[0] == 1 and out.label_complete.iloc[0]


def test_zero_diastolic_is_treated_as_missing():
    out = compute_metabolic_syndrome_target(pd.DataFrame([_person(BPXDI1=0.0, BPXDI2=90.0)]))
    assert out.dbp_mean.iloc[0] == 90.0 and out.c_bp.iloc[0] == 1


# ---------------------------------------------------------- minute features ----
def _day(wake_minutes=900, mims_level=20.0):
    pred = np.full(mf.MIN_PER_DAY, 2)                    # sleep wear
    pred[:wake_minutes] = 1                              # wake wear
    mims = np.where(pred == 1, mims_level, 1.0)
    mims[: wake_minutes // 2] = 3.0                      # first half of the day sedentary
    return mims.astype(float), pred, np.ones(mf.MIN_PER_DAY, bool)


def test_day_features_wear_and_sedentary():
    f = mf.day_features(*_day(wake_minutes=900))
    assert f["wake_wear_min"] == 900
    assert f["sleep_wear_min"] == 540
    assert f["sedentary_fraction"] == pytest.approx(0.5)
    assert f["sedentary_bouts_30min"] == 1                 # one 450-min sedentary run


def test_flagged_minutes_are_not_wear():
    mims, pred, ok = _day(wake_minutes=900)
    ok[:400] = False
    assert mf.day_features(mims, pred, ok)["wake_wear_min"] == 500


def test_participant_needs_three_valid_days():
    rows = []
    for d in range(1, 10):
        mims, pred, ok = _day(wake_minutes=900 if d in (2, 3) else 300)
        rows.append(pd.DataFrame({"day": d, "mims": mims, "pred": pred, "ok": ok,
                                  "ssn": np.arange(mf.MIN_PER_DAY) * mf.SAMPLES_PER_MIN}))
    df = pd.concat(rows)
    feats, days = mf.participant_features(1, df.day.to_numpy(), np.ones(len(df), int) * 3,
                                          df.ssn.to_numpy(), df.mims.to_numpy(), df.pred.to_numpy(),
                                          df.ok.to_numpy())
    assert feats["n_valid_days"] == 2


# ------------------------------------------------------------- transformers ----
def test_intensity_tertiles_split_training_volume_in_thirds():
    rng = np.random.default_rng(0)
    H = rng.uniform(0, 10, size=(200, len(mf.HIST_COLS)))
    t = IntensityTertiles().fit(H)
    out = t.transform(H)
    shares = out.sum(axis=0) / out.sum()
    assert out.shape == (200, 3)
    assert np.allclose(out.sum(axis=1), H.sum(axis=1))
    assert np.all(np.abs(shares - 1 / 3) < 0.05)


def test_activity_phenotypes_shape_and_names():
    rng = np.random.default_rng(1)
    P = np.vstack([rng.normal(1, 0.1, (50, 24)), rng.normal(2, 0.1, (50, 24))])
    t = ActivityPhenotypes(n_clusters=2).fit(P)
    out = t.transform(P)
    assert out.shape == (100, 3 + 1)
    # phenotype_1 = the more active cluster
    assert out[:50, 3].sum() == 0 and out[50:, 3].sum() == 50
    assert list(t.get_feature_names_out()) == ["pca_score_1", "pca_score_2", "pca_score_3", "phenotype_1"]


# --------------------------------------------------------------- feature sets ----
def test_feature_sets_are_nested_and_leak_free():
    s0, sa, sb = (set(all_columns(s)) for s in FEATURE_SETS)
    assert s0 < sa < sb
    forbidden = {"metabolic_syndrome_target", "BMXWAIST", "LBXTR", "LBDHDD", "LBXGLU", "BPXSY1",
                 "c_waist", "criteria_sum", "WTSAF2YR", "split", "SEQN"}
    assert not forbidden & sb


def test_set_b_has_pipeline_fitted_blocks():
    spec = columns_for("Set B")
    assert len(spec["hist"]) == len(mf.HIST_COLS) and len(spec["profile"]) == 24
    assert columns_for("Set A")["hist"] == []


def test_pipeline_fits_on_synthetic_data():
    from src.models.classifiers import get_models
    from src.models.pipeline import build_pipeline, feature_names, with_probabilities

    rng = np.random.default_rng(2)
    n = 120
    X = pd.DataFrame({c: rng.normal(size=n) for c in all_columns("Set B")})
    for c in mf.HIST_COLS:
        X[c] = rng.uniform(0, 5, n)
    X["race"] = rng.choice(["a", "b", "c"], n)
    X["education"] = rng.choice(["x", "y"], n)
    X["smoking_status"] = rng.choice(["never", "current"], n)
    X["female"] = rng.integers(0, 2, n)
    X["cycle_2013_2014"] = rng.integers(0, 2, n)
    X.loc[:5, "income_poverty_ratio"] = np.nan
    y = pd.Series(rng.integers(0, 2, n))
    for name in ["Logistic Regression", "Support Vector Machine", "Gaussian Naive Bayes"]:
        pipe = with_probabilities(build_pipeline("Set B", get_models()[name])).fit(X, y)
        p = pipe.predict_proba(X)[:, 1]
        assert p.shape == (n,) and np.all((p >= 0) & (p <= 1))
    names = feature_names(build_pipeline("Set B", get_models()["Logistic Regression"]).fit(X, y))
    assert "min_high_intensity" in names and "pca_score_1" in names


def test_all_eight_models_defined():
    from src.models.classifiers import MODEL_NAMES, get_models, get_param_grids
    assert len(MODEL_NAMES) == 8
    assert set(get_models()) == set(get_param_grids()) == set(MODEL_NAMES)
