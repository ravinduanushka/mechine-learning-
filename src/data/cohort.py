"""Build the analytic cohort (proposal 4.1-4.3, Figure 2).

Steps, each recorded in the attrition table:
  1. all participants with accelerometry (PAXDAY)
  2. adults aged >= 20
  3. not pregnant (metabolic-syndrome thresholds do not apply in pregnancy)
  4. in the official fasting subsample (WTSAF2YR > 0)
  5. all five label components known
  6. >= 3 valid days (>= 600 wake-wear minutes on days 2-8, from PAXMIN)

Outputs
  data/interim/clinical_labels.parquet                 every adult, all clinical columns
  data/interim/quarantined_clinical_biomarkers.parquet label inputs for the cohort (NEVER features)
  data/processed/clean_cohort_base.parquet             safe columns + target, one row per participant
  reports/tables/cohort_attrition.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from src.data.labels import COMPONENTS, compute_metabolic_syndrome_target

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "nhanes"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
TARGET = "metabolic_syndrome_target"

CYCLES = {"2011-2012": "G", "2013-2014": "H"}
CLINICAL_COLUMNS = {
    "DEMO": ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "INDFMPIR", "RIDEXPRG"],
    "BMX": ["SEQN", "BMXWAIST"],
    "BPX": ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"],
    "BPQ": ["SEQN", "BPQ050A", "BPQ100D"],
    "GLU": ["SEQN", "LBXGLU", "WTSAF2YR"],
    "TRIGLY": ["SEQN", "LBXTR"],
    "HDL": ["SEQN", "LBDHDD"],
    "DIQ": ["SEQN", "DIQ050", "DIQ070"],
    "SMQ": ["SEQN", "SMQ020", "SMQ040"],
}
BIOMARKER_COLUMNS = (["BMXWAIST", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2",
                      "BPXDI3", "BPXDI4", "sbp_mean", "dbp_mean", "BPQ050A", "BPQ100D", "LBXGLU",
                      "LBXTR", "LBDHDD", "DIQ050", "DIQ070"] + COMPONENTS + ["criteria_sum"])


def _read(name: str, columns: list[str]) -> pd.DataFrame:
    df, _ = pyreadstat.read_xport(str(RAW / name), encoding="latin1")
    df = df[[c for c in columns if c in df.columns]].copy()
    df["SEQN"] = df["SEQN"].astype("int64")
    return df


def load_clinical() -> pd.DataFrame:
    """All DEMO participants of both cycles, left-joined with every clinical file."""
    frames = []
    for cycle, s in CYCLES.items():
        df = _read(f"DEMO_{s}.XPT", CLINICAL_COLUMNS["DEMO"])
        for key, cols in CLINICAL_COLUMNS.items():
            if key != "DEMO":
                df = df.merge(_read(f"{key}_{s}.XPT", cols), on="SEQN", how="left")
        df["survey_cycle"] = cycle
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def smoking_status(smq020: pd.Series, smq040: pd.Series) -> pd.Series:
    """never (<100 cigarettes), former, current; unknown when not answered."""
    out = pd.Series("unknown", index=smq020.index, dtype=object)
    out[smq020 == 2] = "never"
    out[(smq020 == 1) & (smq040 == 3)] = "former"
    out[(smq020 == 1) & smq040.isin([1, 2])] = "current"
    return out


def education_level(dmdeduc2: pd.Series) -> pd.Series:
    """DMDEDUC2 1-5 -> 3 levels; 7/9 (refused / don't know) -> missing."""
    m = {1: "less_than_hs", 2: "less_than_hs", 3: "high_school", 4: "some_college", 5: "college_grad"}
    return dmdeduc2.map(m)


def accelerometry_ids() -> set[int]:
    ids = set()
    for s in CYCLES.values():
        ids |= set(_read(f"PAXDAY_{s}.XPT", ["SEQN"])["SEQN"].unique())
    return ids


def build_cohort(wear: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """wear: index SEQN with column n_valid_days (from src.features.minute_features)."""
    clin = compute_metabolic_syndrome_target(load_clinical())
    INTERIM.mkdir(parents=True, exist_ok=True)
    clin.to_parquet(INTERIM / "clinical_labels.parquet", index=False)

    steps = []
    cur = clin[clin["SEQN"].isin(accelerometry_ids())]
    steps.append(("All participants with accelerometry", cur))
    cur = cur[cur["RIDAGEYR"] >= 20]
    steps.append(("Adults aged >= 20 years", cur))
    cur = cur[cur["RIDEXPRG"] != 1]
    steps.append(("Not pregnant", cur))
    cur = cur[cur["WTSAF2YR"].fillna(0) > 0]
    steps.append(("In fasting subsample (WTSAF2YR > 0)", cur))
    cur = cur[cur["label_complete"]]
    steps.append(("All 5 label components known", cur))
    valid = wear.loc[wear["n_valid_days"] >= 3].index
    cur = cur[cur["SEQN"].isin(valid)]
    steps.append((">= 3 valid days (>= 600 wake-wear min, days 2-8)", cur))

    attrition = pd.DataFrame([{"step": name, "n": len(df), "n_2011_2012": int((df.survey_cycle == "2011-2012").sum()),
                               "n_2013_2014": int((df.survey_cycle == "2013-2014").sum()),
                               "prevalence": float(df[TARGET].mean()) if df[TARGET].notna().any() else np.nan}
                              for name, df in steps])
    attrition["excluded"] = (-attrition["n"].diff()).fillna(0).astype(int)

    cohort = cur.copy()
    cohort[TARGET] = cohort[TARGET].astype(int)
    cohort["smoking_status"] = smoking_status(cohort["SMQ020"], cohort["SMQ040"])
    cohort["education"] = education_level(cohort["DMDEDUC2"])
    cohort = cohort.merge(wear[["n_valid_days"]], left_on="SEQN", right_index=True, how="left")

    cohort[["SEQN"] + BIOMARKER_COLUMNS].to_parquet(
        INTERIM / "quarantined_clinical_biomarkers.parquet", index=False)
    safe = cohort[["SEQN", "survey_cycle", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "education",
                   "INDFMPIR", "smoking_status", "n_valid_days", "WTSAF2YR", TARGET]].rename(
        columns={"INDFMPIR": "income_poverty_ratio"})
    PROCESSED.mkdir(parents=True, exist_ok=True)
    safe.to_parquet(PROCESSED / "clean_cohort_base.parquet", index=False)
    TABLES.mkdir(parents=True, exist_ok=True)
    attrition.to_csv(TABLES / "cohort_attrition.csv", index=False)
    return safe, attrition
