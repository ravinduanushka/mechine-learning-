"""Harmonised metabolic-syndrome label (Alberti et al. 2009, proposal Table 2).

target = 1 if at least 3 of the 5 components are abnormal, else 0.

A component is NaN when its measurement is missing and no medication answer
makes it abnormal anyway; such participants are removed by the cohort builder
(proposal 4.2: "participants with missing parts of their labels are removed").
"""

import numpy as np
import pandas as pd

COMPONENTS = ["c_waist", "c_trig", "c_hdl", "c_bp", "c_glu"]


def _component(abnormal_value: pd.Series, measured: pd.Series, on_medication: pd.Series) -> pd.Series:
    """1 if medication or abnormal measurement, 0 if measured and normal, NaN if unknown."""
    out = pd.Series(np.nan, index=abnormal_value.index)
    out[measured] = abnormal_value[measured].astype(float)
    out[on_medication.fillna(False).astype(bool)] = 1.0
    return out


def compute_metabolic_syndrome_target(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    male = data["RIAGENDR"] == 1
    female = data["RIAGENDR"] == 2
    no_med = pd.Series(False, index=data.index)

    # Medication answers: 1 = yes. Unanswered (skip pattern: never told) = not on medication.
    med_lipid = data.get("BPQ100D", pd.Series(np.nan, index=data.index)) == 1
    med_bp = data.get("BPQ050A", pd.Series(np.nan, index=data.index)) == 1
    med_glu = (data.get("DIQ050", pd.Series(np.nan, index=data.index)) == 1) | \
              (data.get("DIQ070", pd.Series(np.nan, index=data.index)) == 1)

    # 1. Waist circumference >= 102 cm (men) / >= 88 cm (women)
    waist = data["BMXWAIST"]
    data["c_waist"] = _component((male & (waist >= 102)) | (female & (waist >= 88)),
                                 waist.notna(), no_med)
    # 2. Triglycerides >= 150 mg/dL or lipid drug treatment
    data["c_trig"] = _component(data["LBXTR"] >= 150, data["LBXTR"].notna(), med_lipid)
    # 3. HDL < 40 (men) / < 50 (women) mg/dL or lipid drug treatment
    hdl = data["LBDHDD"]
    data["c_hdl"] = _component((male & (hdl < 40)) | (female & (hdl < 50)), hdl.notna(), med_lipid)
    # 4. Blood pressure: mean of available readings, SBP >= 130 or DBP >= 85, or antihypertensives
    sbp = data[[c for c in ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"] if c in data]].mean(axis=1)
    dbp_raw = data[[c for c in ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"] if c in data]]
    dbp = dbp_raw.where(dbp_raw > 0).mean(axis=1)          # NHANES records unreadable DBP as 0
    data["sbp_mean"], data["dbp_mean"] = sbp, dbp
    data["c_bp"] = _component((sbp >= 130) | (dbp >= 85), sbp.notna() & dbp.notna(), med_bp)
    # 5. Fasting glucose >= 100 mg/dL or glucose-lowering drugs (insulin or pills)
    data["c_glu"] = _component(data["LBXGLU"] >= 100, data["LBXGLU"].notna(), med_glu)

    data["criteria_sum"] = data[COMPONENTS].sum(axis=1, min_count=len(COMPONENTS))
    data["label_complete"] = data[COMPONENTS].notna().all(axis=1)
    data["metabolic_syndrome_target"] = np.where(
        data["label_complete"], (data["criteria_sum"] >= 3).astype(float), np.nan)
    return data
