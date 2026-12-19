"""Nested feature sets (proposal 4.4, Table 3): Set 0 ⊂ Set A ⊂ Set B; Set C, D add to B; Set E is selected.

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

# --- Set C adds the new features of src/features/extra_features.py
EXTRA_GROUPS = {
    "Sustained effort": ["peak_10min_mims", "peak_60min_mims", "longest_active_bout_min", "best_day_peak_1min"],
    "Time of day": ["morning_share", "evening_share", "night_share"],
    "Sleep and rest": ["l5_mims", "sleep_wakeups_per_hour", "sleep_min_sd"],
    "Age interactions": ["age_squared", "age_x_female", "age_x_peak_1min"],
}
EXTRA_COLS = [c for cols in EXTRA_GROUPS.values() for c in cols]

# --- Set D = Set B + questionnaire answers of src/features/lifestyle_features.py
LIFESTYLE_GROUPS = {
    "Family history": ["family_diabetes", "family_early_heart"],
    "Alcohol": ["current_drinker", "drinks_per_drinking_day", "log_drinks_per_week"],
    "Diet": ["diet_kcal", "diet_fiber_per_1000kcal", "diet_sodium_per_1000kcal", "diet_sugar_pct",
             "diet_protein_pct", "diet_satfat_pct"],
}
LIFESTYLE_COLS = [c for cols in LIFESTYLE_GROUPS.values() for c in cols]
FAMILY_AND_DIET = LIFESTYLE_GROUPS["Family history"] + LIFESTYLE_GROUPS["Diet"]   # alcohol dropped in Set E

# --- Set E = the 27 columns kept by training-CV group selection (watch + questionnaire + exam),
#     built by src/features/clinical_features.py. Not nested in Set B: only the watch features
#     that raised training CV AUC are kept (basic activity + resting pulse).
CLINICAL_GROUPS = {
    "Resting pulse (watch)": ["resting_pulse"],
    "Self-rated health": ["self_rated_health"],
    "Thinks overweight": ["thinks_overweight"],
    "Self-reported BMI": ["self_reported_bmi"],
    "Blood pressure": ["systolic_bp", "diastolic_bp", "pulse_pressure", "mean_arterial_pressure",
                       "on_bp_medication", "bp_high_or_treated"],
}
CLINICAL_COLS = [c for cols in CLINICAL_GROUPS.values() for c in cols]
SETE_WATCH = SETA_NUMERIC + ["resting_pulse"]

FEATURE_SETS = ["Set 0", "Set A", "Set B"]      # main experiment E1
ALL_SETS = FEATURE_SETS + ["Set C", "Set D", "Set E"]


def columns_for(feature_set: str) -> dict:
    """Column groups that a feature set uses."""
    if feature_set == "Set E":
        return {"numeric": ["age", "income_poverty_ratio"] + SETA_NUMERIC
                           + FAMILY_AND_DIET + CLINICAL_COLS,
                "binary": ["female"], "categorical": list(SET0_CATEGORICAL), "hist": [], "profile": []}
    spec = {"numeric": list(SET0_NUMERIC), "binary": list(SET0_BINARY),
            "categorical": list(SET0_CATEGORICAL), "hist": [], "profile": []}
    if feature_set in ("Set A", "Set B", "Set C", "Set D"):
        spec["numeric"] += SETA_NUMERIC
    if feature_set in ("Set B", "Set C", "Set D"):
        spec["numeric"] += SETB_NUMERIC
        spec["hist"] = list(SETB_HIST)
        spec["profile"] = list(SETB_PROFILE)
    if feature_set == "Set C":
        spec["numeric"] += EXTRA_COLS
    if feature_set == "Set D":
        spec["numeric"] += LIFESTYLE_COLS
    if feature_set not in ALL_SETS:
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
