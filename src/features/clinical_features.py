"""Watch, questionnaire and exam features for Set E: resting pulse, self-rated health, weight
perception, self-reported BMI and blood pressure.

Run once:  python -m src.features.clinical_features
Input:     BPX, BPQ, HSQ and WHQ files of NHANES 2011-12 (G) and 2013-14 (H), downloaded from the CDC
Output:    data/processed/clinical_features.parquet

Resting pulse is what a wrist watch measures (optical heart rate); NHANES takes it in the exam.
Blood pressure is part of the metabolic-syndrome label: `bp_high_or_treated` is the label's BP
criterion itself (>= 130/85 mmHg or on BP medication), and the other BP columns measure it.
Set E therefore holds one of the five label criteria. Waist, triglycerides, HDL and glucose,
and the medicines for them, stay out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.feature_sets import CLINICAL_COLS
from src.features.lifestyle_features import PROCESSED, read_file

OUT = PROCESSED / "clinical_features.parquet"

BPX = ["BPXPLS"] + [f"BPXSY{i}" for i in range(1, 5)] + [f"BPXDI{i}" for i in range(1, 5)]
BPQ = ["BPQ050A"]
HSQ = ["HSD010"]
WHQ = ["WHD010", "WHD020", "WHQ030"]


def blood_pressure(bpx: pd.DataFrame, bpq: pd.DataFrame) -> pd.DataFrame:
    """Mean of up to four readings; a diastolic reading of 0 is not a real value."""
    sbp = bpx[[f"BPXSY{i}" for i in range(1, 5)]].mean(axis=1)
    dbp = bpx[[f"BPXDI{i}" for i in range(1, 5)]].replace(0, np.nan).mean(axis=1)
    on_med = (bpq["BPQ050A"] == 1).astype(float)            # not asked (no BP diagnosis) -> 0
    return pd.DataFrame({"resting_pulse": bpx["BPXPLS"],
                         "systolic_bp": sbp, "diastolic_bp": dbp,
                         "pulse_pressure": sbp - dbp,
                         "mean_arterial_pressure": dbp + (sbp - dbp) / 3,
                         "on_bp_medication": on_med,
                         "bp_high_or_treated": ((sbp >= 130) | (dbp >= 85) | (on_med == 1)).astype(float)})


def self_report(hsq: pd.DataFrame, whq: pd.DataFrame) -> pd.DataFrame:
    """Self-rated health 1 (excellent) .. 5 (poor); refused / don't know (7, 9, 7777, 9999) -> missing."""
    weight_lb = whq["WHD020"].where(whq["WHD020"] < 7777)
    height_in = whq["WHD010"].where(whq["WHD010"] < 7777)
    return pd.DataFrame({"self_rated_health": hsq["HSD010"].where(hsq["HSD010"].between(1, 5)),
                         "thinks_overweight": (whq["WHQ030"] == 1).astype(float).where(whq["WHQ030"].isin([1, 2, 3])),
                         "self_reported_bmi": 703 * weight_lb / height_in ** 2})


def run() -> pd.DataFrame:
    ids = pd.read_parquet(PROCESSED / "analysis_dataset.parquet", columns=["age"]).index
    bp = blood_pressure(read_file("BPX", BPX).reindex(ids), read_file("BPQ", BPQ).reindex(ids).fillna({"BPQ050A": 0}))
    X = pd.concat([bp, self_report(read_file("HSQ", HSQ).reindex(ids), read_file("WHQ", WHQ).reindex(ids))],
                  axis=1)[CLINICAL_COLS]
    X.to_parquet(OUT)
    summary = X.describe().T[["mean", "std", "min", "50%", "max"]]
    summary.insert(0, "missing_%", X.isna().mean() * 100)
    print(summary.round(2).to_string())
    return X


if __name__ == "__main__":
    run()
