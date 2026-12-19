"""Lifestyle features (Set D = Set B + these): family history, alcohol and diet.

Run once:  python -m src.features.lifestyle_features
Input:     MCQ, ALQ and DR1TOT files of NHANES 2011-12 (G) and 2013-14 (H), downloaded from the CDC
Output:    data/processed/lifestyle_features.parquet

These are questionnaire answers. None of them is used to define the
metabolic-syndrome label (waist, triglycerides, HDL, blood pressure, glucose).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from src.data.load_data import download_nhanes_file
from src.features.feature_sets import LIFESTYLE_COLS

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "nhanes"
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "lifestyle_features.parquet"
CYCLES = {"2011-2012": "G", "2013-2014": "H"}

MCQ = ["MCQ300A", "MCQ300C"]
ALQ = ["ALQ101", "ALQ110", "ALQ120Q", "ALQ120U", "ALQ130"]
DIET = ["DR1DRSTZ", "DR1TKCAL", "DR1TPROT", "DR1TSUGR", "DR1TFIBE", "DR1TSFAT", "DR1TSODI"]


def read_file(name: str, columns: list[str]) -> pd.DataFrame:
    """Both cycles of one NHANES file, indexed by SEQN."""
    frames = []
    for cycle, letter in CYCLES.items():
        path = download_nhanes_file(cycle, f"{name}_{letter}.XPT", output_dir=str(RAW))
        df, _ = pyreadstat.read_xport(path, encoding="latin1")
        df.columns = df.columns.str.upper()              # 2011-12 writes MCQ300a, 2013-14 writes MCQ300A
        absent = set(columns) - set(df.columns)
        if absent:
            raise KeyError(f"{name}_{letter}.XPT has no column {sorted(absent)}")
        frames.append(df[["SEQN"] + columns])
    out = pd.concat(frames)
    out["SEQN"] = out["SEQN"].astype("int64")
    out = out.set_index("SEQN").astype(float)
    return out.mask(out.abs() < 1e-10, 0.0)              # XPT files store 0 as 5.4e-79


def family_history(q: pd.DataFrame) -> pd.DataFrame:
    """1 = yes, 2 = no; refused (7) and don't know (9) become missing."""
    yes_no = {1.0: 1.0, 2.0: 0.0}
    return pd.DataFrame({"family_diabetes": q["MCQ300C"].map(yes_no),
                         "family_early_heart": q["MCQ300A"].map(yes_no)})


def alcohol(q: pd.DataFrame) -> pd.DataFrame:
    """Frequency (per week / month / year) x drinks per drinking day -> drinks per week."""
    times = q["ALQ120Q"].where(q["ALQ120Q"] < 777)                        # 777 refused, 999 don't know
    per_year = q["ALQ120U"].map({1.0: 52.0, 2.0: 12.0, 3.0: 1.0})
    days_per_week = (times * per_year / 52).clip(upper=7)
    amount = q["ALQ130"].where(q["ALQ130"] < 777).clip(upper=20)          # cap extreme answers

    # never drank 12 drinks in life, or drank on 0 days last year -> a real zero, not missing
    none = (q["ALQ110"] == 2) | (times == 0)
    days_per_week, amount = days_per_week.mask(none, 0.0), amount.mask(none, 0.0)
    drinker = pd.Series(np.where(days_per_week.isna(), np.nan, days_per_week > 0), index=q.index, dtype=float)
    return pd.DataFrame({"current_drinker": drinker,
                         "drinks_per_drinking_day": amount,
                         "log_drinks_per_week": np.log1p(days_per_week * amount)})


def diet(q: pd.DataFrame) -> pd.DataFrame:
    """First 24-hour recall. Nutrients are relative to energy, so big eaters and small eaters compare fairly."""
    ok = (q["DR1DRSTZ"] == 1) & q["DR1TKCAL"].between(500, 8000)          # reliable and plausible recall
    q = q.where(ok)
    kcal = q["DR1TKCAL"]
    return pd.DataFrame({"diet_kcal": kcal,
                         "diet_fiber_per_1000kcal": q["DR1TFIBE"] / kcal * 1000,
                         "diet_sodium_per_1000kcal": q["DR1TSODI"] / kcal * 1000,
                         "diet_sugar_pct": q["DR1TSUGR"] * 4 / kcal * 100,       # 4 kcal per gram
                         "diet_protein_pct": q["DR1TPROT"] * 4 / kcal * 100,
                         "diet_satfat_pct": q["DR1TSFAT"] * 9 / kcal * 100})     # 9 kcal per gram


def run() -> pd.DataFrame:
    ids = pd.read_parquet(PROCESSED / "analysis_dataset.parquet", columns=["age"]).index
    X = pd.concat([family_history(read_file("MCQ", MCQ).reindex(ids)),
                   alcohol(read_file("ALQ", ALQ).reindex(ids)),
                   diet(read_file("DR1TOT", DIET).reindex(ids))], axis=1)[LIFESTYLE_COLS]
    X.to_parquet(OUT)
    summary = X.describe().T[["mean", "std", "min", "50%", "max"]]
    summary.insert(0, "missing_%", X.isna().mean() * 100)
    print(summary.round(2).to_string())
    return X


if __name__ == "__main__":
    run()
