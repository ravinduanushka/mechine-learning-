"""Clinical BMI (Set E = Set D + this one column), added on the lecturer's advice.

Run once:  python -m src.features.clinical_bmi
Input:     BMX_G.XPT and BMX_H.XPT (NHANES body measures, downloaded from the CDC if missing)
Output:    data/processed/clinical_bmi.parquet  (index SEQN, one column: clinical_bmi)

Only BMXBMI is taken. Waist circumference (BMXWAIST), which defines one of the five
metabolic-syndrome criteria, stays quarantined and is never a feature. BMI is not part of
the label definition, but it is measured at the same body exam and correlates strongly
with waist, so results with and without it are always reported side by side (E16).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyreadstat

from src.data.load_data import download_nhanes_file

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "nhanes"
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "clinical_bmi.parquet"
CYCLES = {"2011-2012": "G", "2013-2014": "H"}


def read_bmi() -> pd.Series:
    """BMXBMI for both cycles, indexed by SEQN."""
    frames = []
    for cycle, letter in CYCLES.items():
        path = download_nhanes_file(cycle, f"BMX_{letter}.XPT", output_dir=str(RAW))
        df, _ = pyreadstat.read_xport(path, usecols=["SEQN", "BMXBMI"])
        frames.append(df)
    out = pd.concat(frames)
    out["SEQN"] = out["SEQN"].astype("int64")
    bmi = out.set_index("SEQN")["BMXBMI"].astype(float)
    return bmi.where(bmi.between(10, 100))          # drop impossible values


def run() -> pd.DataFrame:
    ids = pd.read_parquet(PROCESSED / "analysis_dataset.parquet", columns=["age"]).index
    X = read_bmi().reindex(ids).rename("clinical_bmi").to_frame()
    X.to_parquet(OUT)
    print(f"clinical BMI known for {X.clinical_bmi.notna().sum()} of {len(X)}; "
          f"median {X.clinical_bmi.median():.1f}, range {X.clinical_bmi.min():.1f}-{X.clinical_bmi.max():.1f}")
    return X


if __name__ == "__main__":
    run()
