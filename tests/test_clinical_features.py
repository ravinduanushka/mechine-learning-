"""Tests for Set E and its watch / questionnaire / exam features."""

import numpy as np
import pandas as pd

from src.features.clinical_features import blood_pressure, self_report
from src.features.feature_sets import CLINICAL_COLS, SETE_WATCH, all_columns


def test_set_e_has_27_columns_with_watch_features():
    cols = all_columns("Set E")
    assert len(cols) == len(set(cols)) == 27
    assert set(SETE_WATCH) <= set(cols) and set(CLINICAL_COLS) <= set(cols)


def test_set_e_has_no_waist_lab_or_other_medication_columns():
    banned = ("bmx", "lbx", "lbd", "waist", "glu", "trig", "hdl", "chol", "diabetes_med", "metabolic")
    assert not [c for c in all_columns("Set E") if c.lower().startswith(banned)]


def test_blood_pressure_mean_and_zero_diastolic():
    nan = np.nan
    bpx = pd.DataFrame({"BPXPLS": [70.0, 80.0],
                        "BPXSY1": [120.0, 140.0], "BPXSY2": [124.0, nan], "BPXSY3": [nan, nan], "BPXSY4": [nan, nan],
                        "BPXDI1": [80.0, 0.0], "BPXDI2": [0.0, 90.0], "BPXDI3": [nan, nan], "BPXDI4": [nan, nan]})
    out = blood_pressure(bpx, pd.DataFrame({"BPQ050A": [0.0, 1.0]}))
    assert list(out["systolic_bp"]) == [122, 140] and list(out["diastolic_bp"]) == [80, 90]
    assert list(out["pulse_pressure"]) == [42, 50] and list(out["resting_pulse"]) == [70, 80]
    assert list(out["on_bp_medication"]) == [0, 1]
    assert list(out["bp_high_or_treated"]) == [0, 1]       # 122/80 untreated -> 0; 140/90 -> 1


def test_self_report_codes():
    hsq = pd.DataFrame({"HSD010": [1.0, 5.0, 9.0]})
    whq = pd.DataFrame({"WHD010": [70.0, 7777.0, 65.0], "WHD020": [200.0, 150.0, 9999.0], "WHQ030": [1.0, 3.0, 9.0]})
    out = self_report(hsq, whq)
    assert list(out["self_rated_health"][:2]) == [1, 5] and np.isnan(out["self_rated_health"][2])
    assert list(out["thinks_overweight"][:2]) == [1, 0] and np.isnan(out["thinks_overweight"][2])
    assert np.isclose(out["self_reported_bmi"][0], 703 * 200 / 70 ** 2) and out["self_reported_bmi"][1:].isna().all()
