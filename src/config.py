"""Paths, constants and the final feature list (one place for every module)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "nhanes"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

DATASET = PROCESSED / "final_dataset.parquet"
STREAMS = [PROCESSED / "minute_streams_cycle_g.parquet", PROCESSED / "minute_streams_cycle_h.parquet"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
TARGET = "metabolic_syndrome_target"
SPLIT = "split"

# The 27 model inputs, grouped as in the README. Chosen by backward / forward group
# selection on training-set cross-validation only (the test set was not used).
# Waist and cholesterol / diabetes medication are left out: they are label criteria themselves.
# Blood pressure stays in; it is one of the five label criteria (see README, Limitation).
FEATURE_GROUPS = {
    "Demographics": ["age", "female", "race", "education", "income_poverty_ratio"],
    "Smoking": ["smoking_status"],
    "Wrist accelerometer": ["total_mims", "wake_wear_min", "sleep_wear_min"],
    "Resting pulse": ["resting_pulse"],
    "Family history": ["family_diabetes", "family_early_heart"],
    "Diet (24-h recall)": ["diet_kcal", "diet_fiber_per_1000kcal", "diet_sodium_per_1000kcal",
                           "diet_sugar_pct", "diet_protein_pct", "diet_satfat_pct"],
    "Self-reported health and weight": ["self_rated_health", "thinks_overweight", "self_reported_bmi"],
    "Blood pressure": ["systolic_bp", "diastolic_bp", "pulse_pressure", "mean_arterial_pressure",
                       "on_bp_medication", "bp_high_or_treated"],
}
CATEGORICAL = ["race", "education", "smoking_status"]
FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
