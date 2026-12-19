"""Questionnaire and examination features of the final model, read from the NHANES XPT files.

Every function returns one row per SEQN. NHANES codes 7 / 9 / 77 / 99 / 7777 / 9999
(refused, don't know) become missing; the pipeline imputes them with training medians.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyreadstat

from src.config import RAW
from src.data.load_data import download_nhanes_file

CYCLES = {"2011-2012": "G", "2013-2014": "H"}


def read_file(name: str, columns: list[str]) -> pd.DataFrame:
    """Both cycles of one NHANES file, indexed by SEQN (downloaded from the CDC if missing)."""
    frames = []
    for cycle, letter in CYCLES.items():
        path = download_nhanes_file(cycle, f"{name}_{letter}.XPT", output_dir=str(RAW))
        df, _ = pyreadstat.read_xport(path, encoding="latin1")
        df.columns = df.columns.str.upper()             # 2011-12 MCQ writes MCQ300a
        frames.append(df[["SEQN"] + columns])
    out = pd.concat(frames)
    out["SEQN"] = out["SEQN"].astype("int64")
    out = out.set_index("SEQN").astype(float)
    return out.mask(out.abs() < 1e-10, 0.0)             # XPT stores 0 as 5.4e-79


def _yes(s: pd.Series, codes=(1,)) -> pd.Series:
    """1 if the answer is one of `codes`, else 0 (also 0 when not asked)."""
    return s.isin(codes).astype(float)


def blood_pressure() -> pd.DataFrame:
    bp = read_file("BPX", ["BPXPLS"] + [f"BPXSY{i}" for i in range(1, 5)] + [f"BPXDI{i}" for i in range(1, 5)])
    q = read_file("BPQ", ["BPQ050A", "BPQ100D"])
    sbp = bp.filter(like="BPXSY").mean(axis=1)
    dbp = bp.filter(like="BPXDI").replace(0, np.nan).mean(axis=1)   # 0 = not measurable
    on_bp = _yes(q["BPQ050A"]).reindex(bp.index).fillna(0)
    return pd.DataFrame({
        "resting_pulse": bp["BPXPLS"],
        "systolic_bp": sbp,
        "diastolic_bp": dbp,
        "pulse_pressure": sbp - dbp,
        "mean_arterial_pressure": dbp + (sbp - dbp) / 3,
        "on_bp_medication": on_bp,
        "bp_high_or_treated": (((sbp >= 130) | (dbp >= 85)) | (on_bp == 1)).astype(float),
        "on_cholesterol_medication": _yes(q["BPQ100D"]).reindex(bp.index).fillna(0),
    })


def diabetes_medication() -> pd.DataFrame:
    q = read_file("DIQ", ["DIQ050", "DIQ070"])
    return pd.DataFrame({"on_diabetes_medication": ((q["DIQ050"] == 1) | (q["DIQ070"] == 1)).astype(float)})


def waist() -> pd.DataFrame:
    b = read_file("BMX", ["BMXWAIST", "BMXHT"])
    return pd.DataFrame({"waist_cm": b["BMXWAIST"], "waist_to_height": b["BMXWAIST"] / b["BMXHT"]})


def self_reported() -> pd.DataFrame:
    h = read_file("HSQ", ["HSD010"])
    w = read_file("WHQ", ["WHD010", "WHD020", "WHQ030"])
    height_in = w["WHD010"].where(~w["WHD010"].isin([7777, 9999]))
    weight_lb = w["WHD020"].where(~w["WHD020"].isin([7777, 9999]))
    out = pd.DataFrame({
        "self_rated_health": h["HSD010"].where(h["HSD010"].between(1, 5)),   # 1 excellent .. 5 poor
        "thinks_overweight": (w["WHQ030"] == 1).astype(float).where(w["WHQ030"].isin([1, 2, 3])),
        "self_reported_bmi": 703 * weight_lb / height_in ** 2,
    }, index=h.index.union(w.index))
    return out


def family_history() -> pd.DataFrame:
    q = read_file("MCQ", ["MCQ300A", "MCQ300C"])
    yes_no = {1.0: 1.0, 2.0: 0.0}
    return pd.DataFrame({"family_diabetes": q["MCQ300C"].map(yes_no),
                         "family_early_heart": q["MCQ300A"].map(yes_no)})


def diet() -> pd.DataFrame:
    """First 24-hour recall; nutrients relative to energy intake."""
    q = read_file("DR1TOT", ["DR1DRSTZ", "DR1TKCAL", "DR1TPROT", "DR1TSUGR", "DR1TFIBE", "DR1TSFAT", "DR1TSODI"])
    q = q.where((q["DR1DRSTZ"] == 1) & q["DR1TKCAL"].between(500, 8000))   # reliable, plausible recall
    kcal = q["DR1TKCAL"]
    return pd.DataFrame({"diet_kcal": kcal,
                         "diet_fiber_per_1000kcal": q["DR1TFIBE"] / kcal * 1000,
                         "diet_sodium_per_1000kcal": q["DR1TSODI"] / kcal * 1000,
                         "diet_sugar_pct": q["DR1TSUGR"] * 4 / kcal * 100,
                         "diet_protein_pct": q["DR1TPROT"] * 4 / kcal * 100,
                         "diet_satfat_pct": q["DR1TSFAT"] * 9 / kcal * 100})


def build(ids: pd.Index) -> pd.DataFrame:
    """All questionnaire / examination features for the cohort `ids`."""
    parts = [blood_pressure(), diabetes_medication(), waist(), self_reported(), family_history(), diet()]
    out = pd.concat([p.reindex(ids) for p in parts], axis=1)
    for c in ["on_bp_medication", "on_cholesterol_medication", "on_diabetes_medication"]:
        out[c] = out[c].fillna(0)
    return out
