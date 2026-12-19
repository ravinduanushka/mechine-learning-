"""Set E = Set D + clinical BMI only; the label measures stay out."""

from src.features.feature_sets import ALL_SETS, BMI_COLS, columns_for


def all_columns(feature_set):
    return [c for group in columns_for(feature_set).values() for c in group]


def test_set_e_adds_only_bmi():
    assert "Set E" in ALL_SETS
    assert set(all_columns("Set E")) - set(all_columns("Set D")) == set(BMI_COLS) == {"clinical_bmi"}
    assert set(all_columns("Set D")) <= set(all_columns("Set E"))


def test_set_e_has_no_label_measure():
    banned = ("bmx", "bpx", "lbx", "lbd", "waist", "glu", "sbp", "dbp", "metabolic", "triglycer", "hdl")
    assert not [c for c in all_columns("Set E") if c.lower().startswith(banned)]


def test_earlier_sets_have_no_bmi():
    for s in ("Set 0", "Set A", "Set B", "Set C", "Set D"):
        assert "clinical_bmi" not in all_columns(s)
