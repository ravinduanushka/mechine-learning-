"""Stage 1: raw NHANES files -> analysis_dataset.parquet (one row per participant).

Run:  python -m src.pipeline.data_stage
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split

from src.data.cohort import CYCLES, INTERIM, PROCESSED, RAW, TABLES, build_cohort
from src.features.feature_sets import SETB_PROFILE, SPLIT, TARGET
from src.data.load_data import NHANES_FILES, download_nhanes_file
from src.features.minute_features import FULL_DAYS, MIN_WAKE_MINUTES, extract_features

RANDOM_STATE = 42
TEST_SIZE = 0.2
CONFIG_PATH = PROCESSED / "pipeline_config.json"
DATASET_PATH = PROCESSED / "analysis_dataset.parquet"
STREAMS = [PROCESSED / "minute_streams_cycle_g.parquet", PROCESSED / "minute_streams_cycle_h.parquet"]

RACE = {1: "mexican_american", 2: "other_hispanic", 3: "nh_white", 4: "nh_black",
        6: "nh_asian", 7: "other_multiracial"}


def ensure_raw_files() -> None:
    """Download the clinical and PAXDAY XPT files from the CDC if they are not cached (git-ignored)."""
    for cycle, files in NHANES_FILES.items():
        suffix = CYCLES[cycle]
        for fname in list(files.values()) + [f"PAXDAY_{suffix}.XPT"]:
            download_nhanes_file(cycle, fname, output_dir=str(RAW))


def minute_features(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-participant minute features (cached in data/interim)."""
    f_path, d_path = INTERIM / "participant_minute_features.parquet", INTERIM / "day_wear_qc.parquet"
    if f_path.exists() and d_path.exists() and not force:
        return pd.read_parquet(f_path), pd.read_parquet(d_path)
    print("Extracting per-day features from the minute streams ...")
    feats, days = extract_features(STREAMS)
    INTERIM.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(f_path)
    days.to_parquet(d_path, index=False)
    return feats, days


def paxday_valid_days() -> pd.Series:
    """Independent check: valid days from the CDC day file (PAXWWMD >= 600, days 2-8)."""
    out = []
    for s in CYCLES.values():
        d, _ = pyreadstat.read_xport(str(RAW / f"PAXDAY_{s}.XPT"), usecols=["SEQN", "PAXDAYD", "PAXWWMD"])
        d["PAXDAYD"] = d["PAXDAYD"].astype(int)
        d["SEQN"] = d["SEQN"].astype("int64")
        ok = d["PAXDAYD"].isin(list(FULL_DAYS)) & (d["PAXWWMD"] >= MIN_WAKE_MINUTES)
        out.append(d[ok].groupby("SEQN").size())
    return pd.concat(out).rename("paxday_valid_days")


def wear_crosscheck(feats: pd.DataFrame, days: pd.DataFrame, cohort_ids) -> dict:
    """Compare minute-derived wake-wear minutes with PAXWWMD and check no one is missing."""
    pax = paxday_valid_days()
    both = feats[["n_valid_days"]].join(pax, how="left").fillna(0)
    agree = float((both["n_valid_days"] == both["paxday_valid_days"]).mean())
    eligible_by_paxday = set(pax[pax >= 3].index)
    in_streams = set(feats.index)
    # people who would be in the cohort by PAXDAY but have no minute data
    clin = pd.read_parquet(INTERIM / "clinical_labels.parquet")
    ok = clin[(clin.RIDAGEYR >= 20) & (clin.RIDEXPRG != 1) & (clin.WTSAF2YR.fillna(0) > 0)
              & clin.label_complete]
    missing = sorted(set(ok.SEQN) & eligible_by_paxday - in_streams)
    return {"participants_in_minute_streams": len(in_streams),
            "valid_day_count_agreement_with_PAXDAY": round(agree, 4),
            "eligible_but_missing_from_streams": len(missing),
            "cohort_size": len(cohort_ids)}


def choose_k(profiles_train: pd.DataFrame, k_range=range(2, 7)) -> tuple[int, pd.DataFrame]:
    """k-means k by silhouette on TRAINING participants only (proposal 4.4)."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(profiles_train)
        rows.append({"k": k, "silhouette": silhouette_score(profiles_train, km.labels_),
                     "inertia": km.inertia_})
    scan = pd.DataFrame(rows)
    return int(scan.loc[scan["silhouette"].idxmax(), "k"]), scan


def run(force_features: bool = False) -> pd.DataFrame:
    ensure_raw_files()
    feats, days = minute_features(force_features)
    safe, attrition = build_cohort(feats[["n_valid_days"]])
    check = wear_crosscheck(feats, days, safe.SEQN)
    print(json.dumps(check, indent=2))
    if check["eligible_but_missing_from_streams"]:
        raise RuntimeError("Some eligible participants have no minute data - re-extract PAXMIN.")

    base = pd.DataFrame({
        "SEQN": safe["SEQN"].astype("int64"),
        "age": safe["RIDAGEYR"].astype(float),
        "female": (safe["RIAGENDR"] == 2).astype(int),
        "race": safe["RIDRETH3"].map(RACE),
        "education": safe["education"],
        "income_poverty_ratio": safe["income_poverty_ratio"],
        "smoking_status": safe["smoking_status"],
        "cycle_2013_2014": (safe["survey_cycle"] == "2013-2014").astype(int),
        "WTSAF2YR": safe["WTSAF2YR"],
        TARGET: safe[TARGET].astype(int),
    }).set_index("SEQN")
    mf = feats.drop(columns=["n_valid_days"])
    data = base.join(safe.set_index("SEQN")[["n_valid_days"]]).join(mf, how="inner")
    assert len(data) == len(safe), "every cohort member must have minute features"

    train_idx, test_idx = train_test_split(data.index, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                                           stratify=data[TARGET])
    data.insert(0, SPLIT, np.where(data.index.isin(train_idx), "train", "test"))

    k, scan = choose_k(data.loc[train_idx, SETB_PROFILE])
    scan.to_csv(TABLES / "kmeans_silhouette_scan.csv", index=False)
    config = {"random_state": RANDOM_STATE, "test_size": TEST_SIZE, "n_clusters": k,
              "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
              "prevalence_train": float(data.loc[train_idx, TARGET].mean()),
              "prevalence_test": float(data.loc[test_idx, TARGET].mean()),
              "wear_crosscheck": check}
    CONFIG_PATH.write_text(json.dumps(config, indent=2))
    data.to_parquet(DATASET_PATH)
    print(attrition.to_string(index=False))
    print(f"analysis dataset: {data.shape}, k-means k = {k}")
    return data


if __name__ == "__main__":
    run()
