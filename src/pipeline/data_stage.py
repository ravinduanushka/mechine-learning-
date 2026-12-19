"""Stage 1: raw NHANES files -> data/processed/final_dataset.parquet (one row per participant).

1. per-participant wear and activity summaries from the PAXMIN minute streams
2. analytic cohort and the metabolic-syndrome label (src.data.cohort)
3. questionnaire / examination features (src.features.final_features)
4. stratified 80 / 20 train-test split

Run:  python -m src.pipeline.data_stage
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (DATASET, FEATURES, INTERIM, PROCESSED, RANDOM_STATE, SPLIT, STREAMS, TABLES, TARGET,
                        TEST_SIZE)
from src.data.cohort import build_cohort
from src.features import final_features
from src.features.minute_features import extract_features

RACE = {1: "mexican_american", 2: "other_hispanic", 3: "nh_white", 4: "nh_black",
        6: "nh_asian", 7: "other_multiracial"}


def minute_features(force: bool = False) -> pd.DataFrame:
    """Per-participant minute features (cached in data/interim; extraction takes several minutes)."""
    path = INTERIM / "participant_minute_features.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    print("Extracting features from the minute streams ...")
    feats, days = extract_features(STREAMS)
    INTERIM.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(path)
    days.to_parquet(INTERIM / "day_wear_qc.parquet", index=False)
    return feats


def run(force_features: bool = False) -> pd.DataFrame:
    feats = minute_features(force_features)
    safe, attrition = build_cohort(feats[["n_valid_days"]])

    base = pd.DataFrame({
        "SEQN": safe["SEQN"].astype("int64"),
        "age": safe["RIDAGEYR"].astype(float),
        "female": (safe["RIAGENDR"] == 2).astype(int),
        "race": safe["RIDRETH3"].map(RACE),
        "education": safe["education"],
        "income_poverty_ratio": safe["income_poverty_ratio"],
        "smoking_status": safe["smoking_status"],
        "survey_cycle": safe["survey_cycle"],
        "WTSAF2YR": safe["WTSAF2YR"],
        TARGET: safe[TARGET].astype(int),
    }).set_index("SEQN")
    data = base.join(feats[["total_mims", "wake_wear_min", "sleep_wear_min"]], how="inner")
    assert len(data) == len(safe), "every cohort member must have minute features"
    data = data.join(final_features.build(data.index))

    train_idx, test_idx = train_test_split(data.index, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                                           stratify=data[TARGET])
    data.insert(0, SPLIT, np.where(data.index.isin(train_idx), "train", "test"))
    data = data[[SPLIT, TARGET, "survey_cycle", "WTSAF2YR"] + FEATURES]
    # activity features that were tried but not selected (used in notebook 03 to show why)
    extra = [c for c in feats.columns if c not in ("total_mims", "wake_wear_min", "sleep_wear_min")]
    feats.loc[data.index, extra].to_parquet(PROCESSED / "activity_candidates.parquet")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    data.to_parquet(DATASET)
    TABLES.mkdir(parents=True, exist_ok=True)
    missing = data[FEATURES].isna().mean().mul(100).round(1).rename("missing_%")
    missing.to_frame().to_csv(TABLES / "feature_missingness.csv")
    info = {"n": len(data), "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
            "prevalence_train": round(float(data.loc[train_idx, TARGET].mean()), 4),
            "prevalence_test": round(float(data.loc[test_idx, TARGET].mean()), 4),
            "n_features": len(FEATURES)}
    (PROCESSED / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(attrition.to_string(index=False))
    print(json.dumps(info, indent=2))
    return data


if __name__ == "__main__":
    run()
