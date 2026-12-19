"""Tests for the new features, the IQR clipper and Set C."""

import numpy as np
import pandas as pd

from src.features.extra_features import day_extra
from src.features.feature_sets import EXTRA_COLS, LIFESTYLE_COLS, all_columns
from src.features.lifestyle_features import alcohol, diet, family_history
from src.pipeline.improvements import IQRClipper


def _day():
    """Asleep 00-06, awake 06-24 at 20 MIMS."""
    M, P = np.full(1440, 20.0), np.ones(1440, int)
    M[:360], P[:360] = 1.0, 2
    return M, P, np.ones(1440, bool)


def test_day_extra_simple_day():
    f = day_extra(*_day())
    assert f["peak_10min_mims"] == 20 and f["l5_mims"] == 1
    assert f["longest_active_bout_min"] == 1080
    assert f["sleep_wakeups_per_hour"] == 1 / 6          # one wake-up in six hours
    assert np.isclose(f["morning_share"], 360 * 20 / (360 + 1080 * 20))


def test_set_c_is_set_b_plus_new_features():
    assert set(all_columns("Set C")) - set(all_columns("Set B")) == set(EXTRA_COLS)
    assert set(all_columns("Set B")) < set(all_columns("Set C"))


def test_set_d_is_set_b_plus_lifestyle():
    assert set(all_columns("Set D")) - set(all_columns("Set B")) == set(LIFESTYLE_COLS)


def test_family_history_codes():
    out = family_history(pd.DataFrame({"MCQ300A": [1.0, 2.0, 9.0], "MCQ300C": [2.0, 1.0, np.nan]}))
    assert list(out["family_early_heart"][:2]) == [1, 0] and np.isnan(out["family_early_heart"][2])
    assert list(out["family_diabetes"][:2]) == [0, 1] and np.isnan(out["family_diabetes"][2])


def test_alcohol_units_zeros_and_missing():
    nan = np.nan
    q = pd.DataFrame({"ALQ101": [1, 1, 2, 1, 1, nan], "ALQ110": [nan, nan, 2, nan, nan, nan],
                      "ALQ120Q": [3, 4, nan, 0, 999, nan], "ALQ120U": [1, 2, nan, nan, nan, nan],
                      "ALQ130": [2, 13, nan, nan, nan, nan]})
    out = alcohol(q)
    assert np.allclose(np.expm1(out["log_drinks_per_week"][:4]), [6, 12, 0, 0])     # week, month, never, not last year
    assert list(out["current_drinker"][:4]) == [1, 1, 0, 0]
    assert out.iloc[4:].isna().all().all()                                          # don't know / not asked


def test_diet_is_relative_to_energy_and_drops_unreliable_recalls():
    row = {"DR1TKCAL": 2000.0, "DR1TPROT": 100.0, "DR1TSUGR": 50.0, "DR1TFIBE": 20.0, "DR1TSFAT": 20.0, "DR1TSODI": 3000.0}
    out = diet(pd.DataFrame([{"DR1DRSTZ": 1.0, **row}, {"DR1DRSTZ": 2.0, **row}]))
    assert list(out.iloc[0]) == [2000, 10, 1500, 10, 20, 9]
    assert out.iloc[1].isna().all()


def test_no_clinical_measurement_in_new_sets():
    banned = ("bmx", "bpx", "lbx", "lbd", "waist", "glu", "sbp", "dbp", "metabolic")
    assert not [c for s in ("Set C", "Set D") for c in all_columns(s) if c.lower().startswith(banned)]


def test_iqr_limits_come_from_training_data_only():
    clip = IQRClipper().fit(pd.DataFrame({"a": np.arange(101.0)}))      # Q1 = 25, Q3 = 75
    out = clip.transform(pd.DataFrame({"a": [-1000.0, 50.0, 1000.0]}))
    assert list(out["a"]) == [-50.0, 50.0, 150.0]
