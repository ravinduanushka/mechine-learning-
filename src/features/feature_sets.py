"""Nested feature sets (proposal 4.4, Table 3): Set 0 ⊂ Set A ⊂ Set B.

The analysis table (data/processed/analysis_dataset.parquet) holds every raw
column. A feature set is a list of columns plus the preprocessing that turns
them into model inputs (see src.models.pipeline.build_preprocessor).
"""

from __future__ import annotations

from src.features.minute_features import HIST_COLS, PROFILE_COLS

TARGET = "metabolic_syndrome_target"
SPLIT = "split"
NON_FEATURES = [TARGET, SPLIT, "WTSAF2YR"]

# --- Set 0: demographic and lifestyle covariates (Table 3, #1-8)
SET0_NUMERIC = ["age", "income_poverty_ratio", "n_valid_days"]
SET0_BINARY = ["female", "cycle_2013_2014"]
SET0_CATEGORICAL = ["race", "education", "smoking_status"]

# --- Set A adds basic activity summaries (#14, #16, #17)
SETA_NUMERIC = ["total_mims", "wake_wear_min", "sleep_wear_min"]

# --- Set B adds engineered features, grouped as in Table 3
ENGINEERED_GROUPS = {
    "Intensity distribution": ["mean_wake_mims", "mims_p50", "mims_p90", "peak_1min_mims",
                               "peak_30min_mims", "intensity_gradient"],
    "Sedentary behaviour": ["sedentary_fraction", "sedentary_bouts_30min",
                            "mean_sedentary_bout_min", "sedentary_breaks_per_hour"],
    "Activity pattern & rhythm": ["active_bouts_10min", "peak_hour_sin", "peak_hour_cos",
                                  "interdaily_stability", "intradaily_variability",
                                  "relative_amplitude", "day_to_day_cv_mims",
                                  "weekend_minus_weekday_mims"],
}
SETB_NUMERIC = [c for cols in ENGINEERED_GROUPS.values() for c in cols]
# fitted inside the pipeline
SETB_HIST = HIST_COLS          # -> min_low/moderate/high_intensity (training tertiles)
SETB_PROFILE = PROFILE_COLS    # -> PC1-PC3 + k-means phenotype

FEATURE_SETS = ["Set 0", "Set A", "Set B"]


def columns_for(feature_set: str) -> dict:
    """Column groups that a feature set uses."""
    spec = {"numeric": list(SET0_NUMERIC), "binary": list(SET0_BINARY),
            "categorical": list(SET0_CATEGORICAL), "hist": [], "profile": []}
    if feature_set in ("Set A", "Set B"):
        spec["numeric"] += SETA_NUMERIC
    if feature_set == "Set B":
        spec["numeric"] += SETB_NUMERIC
        spec["hist"] = list(SETB_HIST)
        spec["profile"] = list(SETB_PROFILE)
    if feature_set not in FEATURE_SETS:
        raise KeyError(feature_set)
    return spec


def all_columns(feature_set: str) -> list[str]:
    return [c for cols in columns_for(feature_set).values() for c in cols]


# Groups used for ablation (E6) and the report: names of model-input features
ABLATION_GROUPS = {
    "Basic activity (Set A)": {"numeric": SETA_NUMERIC},
    **{g: {"numeric": cols} for g, cols in ENGINEERED_GROUPS.items()},
    "Intensity tertiles": {"hist": SETB_HIST},
    "Unsupervised (PCA + k-means)": {"profile": SETB_PROFILE},
}
