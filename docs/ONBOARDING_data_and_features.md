# Onboarding guide: dataset, preprocessing and feature engineering

This guide is for an engineer joining the project. It covers the raw data, how the cohort and label are built, every file in `data/processed/`, and every feature, with real numbers taken from the files on 17 Dec 2026. Section 9 lists known problems and open work.

---

> **Status (v2, branch `feature/end-to-end-pipeline`):** sections 2–8 describe the **v1** pipeline.
> All ten known issues in section 9 are now fixed by the v2 pipeline (`src/pipeline/`, `src/data/cohort.py`,
> `src/features/minute_features.py`, `src/features/transformers.py`). See the README section "What changed
> from v1". Issue 5 (cholesterol medicine counted for both TG and HDL) is kept on purpose, because it
> follows the proposal's Table 2. The new cohort is 3,701 participants; the v2 notebooks are
> `notebooks/01_…` to `06_…`.

## 0. The pipeline in one picture

```
NHANES clinical files (.XPT, CDC)          NHANES accelerometer files (.XPT, CDC)
DEMO BMX BPX BPQ GLU TRIGLY HDL DIQ SMQ    PAXDAY_G/H (1 row / day)   PAXMIN_G/H (1 row / minute)
        │                                         │                         │
        ▼  src/data/build_cohort.py               │                         │
  adults ≥20, complete fasting labs               │                         │
  + MetS label (src/data/labels.py)               │                         │
  data/interim/nhanes_2011_2014_clinical_labels   │                         │
        │                                         ▼                         │
        └──────────── inner join on SEQN ◄── wear compliance (≥3 days)      │
                              │  src/data/prepare_handover.py               │
                ┌─────────────┴───────────────┐                             │
                ▼                             ▼                             ▼
  data/interim/quarantined_        data/processed/clean_cohort_base   minute_streams_cycle_g/h
  clinical_biomarkers (LEAKY)      (4,603 × 10, safe columns)        (52.5 M minute rows)
                                              │                             │
                                              ▼   notebook 03 + src/features/build_features.py
                                   feature_set_0 / feature_set_a / feature_set_b (+ train/test split)
                                              │
                                              ▼   notebook 04 + src/features/select_features.py
                                   selected_features.json
                                              │
                                              ▼   notebook 05 (models) → notebook 06 (evaluation)
```

Notebook to code map:

| Notebook | Owner | What it does | Main code |
|---|---|---|---|
| `01_data_preprocessing.ipynb` | Member 1 | Download XPT files, build cohort, label, wear filter, cut minute streams | `src/data/*.py` |
| `02_eda.ipynb` | Member 1 | Missing values, boxplots, class balance, attrition diagram | `scripts/eda_initial.py` |
| `03_feature_engineering.ipynb` | Member 2 | Minute streams → typical-day profiles → Set 0/A/B, train/test split | `src/features/minute_loader.py`, `build_features.py`, `data_io.py` |
| `04_feature_selection.ipynb` | Member 2 | Filter / tree / L1 / RFECV / consensus selection inside CV | `src/features/select_features.py`, `selectors.py` |
| `05_model_training.ipynb` | Member 3 | Tuning LR, RF, GB on each set | `src/models/` |
| `06_evaluation_insights.ipynb` | Member 4 | Test metrics, CIs, DeLong, importance, E4–E6 | `src/evaluation/` |

`data/raw/` and `data/interim/` are git-ignored and are **not on this machine**; get them from the team Google Drive. Everything in `data/processed/` is present.

---

## 1. Raw data sources

### 1.1 NHANES clinical / questionnaire files (`src/data/load_data.py`)
Downloaded from `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/`. Suffix `_G` = 2011–2012, `_H` = 2013–2014. Every file is keyed by **`SEQN`** (participant id).

| File | Columns read | Meaning | Used for |
|---|---|---|---|
| DEMO | `RIDAGEYR`, `RIAGENDR`, `RIDRETH3` | age (years, top-coded 80), sex (1 male, 2 female), race/ethnicity | features |
| BMX | `BMXWAIST` | waist circumference, cm | label only |
| BPX | `BPXSY1–4`, `BPXDI1–4` | up to 4 systolic / diastolic readings | label only |
| BPQ | `BPQ050A`, `BPQ100D` | taking BP medicine; taking cholesterol medicine | label only |
| GLU | `LBXGLU`, `WTSAF2YR` | fasting glucose mg/dL; fasting-subsample weight | label; weight for E4 |
| TRIGLY | `LBXTR` | triglycerides mg/dL | label only |
| HDL | `LBDHDD` | HDL cholesterol mg/dL | label only |
| DIQ | `DIQ050`, `DIQ070` | taking insulin; taking diabetes pills | label only |
| SMQ | `SMQ020`, `SMQ040` | ever smoked 100 cigarettes; smoke now (1 every day, 2 some days, 3 not at all) | feature (`smoking_status`) |

`RIDRETH3` codes: 1 Mexican American, 2 Other Hispanic, 3 Non-Hispanic White, 4 Non-Hispanic Black, 6 Non-Hispanic Asian, 7 Other / multi-racial.

Not pulled although the proposal lists them: `DMDEDUC2` (education), `INDFMPIR` (income-to-poverty ratio).

### 1.2 Accelerometer files
Device: ActiGraph GT3X+, non-dominant wrist, 80 Hz, worn ~7 full days + partial day 1 and last day (up to 9 day records).

**PAXDAY (one row per participant-day)** — important columns from the CDC codebook:

| Column | Label | Unit |
|---|---|---|
| `PAXDAYD` | day of wear 1–9 | – |
| `PAXWWMD` | valid **wake-wear** minutes | minutes |
| `PAXSWMD` | valid sleep-wear minutes | minutes |
| `PAXNWMD` | valid non-wear minutes | minutes |
| `PAXVMD` | minutes of valid data, no QC flag | minutes |
| `PAXAISMD` | **80 Hz samples in idle sleep mode** | 80 Hz samples (max 6,912,000) |
| `PAXMTSD` | daily MIMS sum | MIMS |

> ⚠ The project currently uses `PAXAISMD` as "wake-wear time". It is not. See section 9, issue 1.

**PAXMIN (one row per participant-minute)** — the project keeps 8 columns:

| Column | Meaning | Values seen |
|---|---|---|
| `SEQN` | participant | |
| `PAXDAYM` | day of wear 1–9 | stored as bytes `b'1'` … `b'9'` |
| `PAXDAYWM` | day of week, 1 = Sunday … 7 = Saturday | bytes |
| `PAXSSNMP` | starting sample number of the minute (80 Hz index; 4800 = 1 minute) | 0 … 5.5e7 |
| `PAXMTSM` | **MIMS triaxial value for the minute** — the main activity signal | 0 … ~600; **−0.01 = could not be computed** |
| `PAXTRANM` | wake/sleep/non-wear transition inside the minute | 0 / 1 |
| `PAXPREDM` | **minute prediction: 1 wake wear, 2 sleep wear, 3 non-wear, 4 unknown** | in a 1 M-row sample: 54% / 30% / 12% / 4% |
| `PAXFLGSM` | quality flag letters (A–Y: spikes, max/min g, invalid neighbours …); empty = clean | 99.96% empty |

MIMS (Monitor-Independent Movement Summary) is a device-independent measure of acceleration per minute. Rough scale in this data: sleep ≈ 0–2, sitting ≈ 2–10, walking ≈ 15–40+.

**No step-count columns exist.** The proposal planned the PhysioNet files (5 step algorithms + activity counts). The project actually used NHANES `PAXMIN`, so every step/cadence/algorithm-disagreement feature is impossible with the current data.

---

## 2. Cohort building and attrition (`src/data/build_cohort.py`)

Per cycle: read DEMO → keep age ≥ 20 → **inner** join BMX, BPX, GLU, TRIGLY, HDL (must exist) and **left** join BPQ, DIQ, SMQ (may be missing) → compute label. Then G and H are concatenated.

| Step | n | Excluded |
|---|---|---|
| All NHANES 2011–2014 participants | 19,931 | |
| Age ≥ 20 | 11,329 | 8,602 under 20 |
| Complete fasting labs (inner joins) | 5,295 (G 2,627, H 2,668) | 6,034 (fasting labs exist only for ~half of adults) |
| Wear compliance (≥3 days passing the filter) | **4,603** | 692 |
| Has ≥3 *complete* 1,440-minute days (feature step) | **4,575** | 28 |

Note: the inner join keeps rows whose lab value is NaN if the row exists in the file. The label code then treats NaN as "not abnormal" (comparisons with NaN are False). So "complete labs" is not strictly enforced — worth checking `quarantined_clinical_biomarkers.parquet` for NaNs.

---

## 3. The label (`src/data/labels.py`)

Harmonised metabolic syndrome (Alberti 2009): `metabolic_syndrome_target = 1` if **≥ 3 of 5** components are abnormal.

| Component | Code rule | Column |
|---|---|---|
| Waist | male **> 102** cm, female ≥ 88 cm | `c_waist` |
| Triglycerides | `LBXTR ≥ 150` **or** `BPQ100D == 1` | `c_trig` |
| HDL | male < 40, female < 50 **or** `BPQ100D == 1` | `c_hdl` |
| Blood pressure | mean of available SBP ≥ 130 or mean DBP ≥ 85 **or** `BPQ050A == 1` | `c_bp` |
| Glucose | `LBXGLU ≥ 100` **or** `DIQ050 == 1` or `DIQ070 == 1` | `c_glu` |

Result in the final cohort: **2,618 negative (56.9%), 1,985 positive (43.1%)**. Higher than the ~35% national prevalence, partly because cholesterol medicine counts for both TG and HDL (section 9).

**Quarantine rule:** every column above plus `c_*` and `criteria_sum` lives only in `data/interim/quarantined_clinical_biomarkers.parquet`. `src/features/data_io.assert_no_target_leakage()` raises if any feature name starts with `BMX`, `BPX`, `LBX`, `LBD`, `RXD`, `RXQ`, `DIQ`, `BPQ` or matches waist/bmi/glucose/etc. BMI is deliberately excluded (proxy for waist).

---

## 4. Wear compliance and minute streams (`src/data/wearable_processor.py`, notebook 01 cell 6)

Intended rule (proposal): a valid day has ≥ 600 wake-wear minutes; keep participants with ≥ 3 valid days.

What the code does: reads `PAXAISMD`, keeps days with `PAXAISMD ≥ 36000` (comment says "36,000 seconds = 600 minutes"), counts them, and stores `mean_daily_wear_mins = mean(PAXAISMD / 60)`. Because `PAXAISMD` is idle-sleep-mode samples, this is not a wear filter (section 9, issue 1). Symptom: 96% of the cohort (4,417 / 4,603) has 9 "valid" days, including the partial days 1 and 9.

Then `PAXMIN_G.xpt` (78.1 M rows) and `PAXMIN_H.xpt` (88.2 M rows) are streamed in 250k-row chunks and only the 4,603 cohort SEQNs are kept:

- `minute_streams_cycle_g.parquet`: 26,256,025 rows × 8, ~100 MB
- `minute_streams_cycle_h.parquet`: 26,242,498 rows × 8, ~95 MB

The categorical columns are stored as raw bytes (`b'1'`). `PAXSSNMP`'s first value shows as 5.4e-79 instead of 0 (SAS float artefact). Load them with `pd.read_parquet(..., columns=[...])`; the full file needs several GB of RAM.

---

## 5. Every file in `data/processed/`

| File | Shape | Row = | Key columns | Produced by |
|---|---|---|---|---|
| `clean_cohort_base.parquet` | 4,603 × 10 | participant | SEQN, survey_cycle, RIDAGEYR, RIAGENDR, RIDRETH3, WTSAF2YR, metabolic_syndrome_target, smoking_status, valid_days_count, mean_daily_wear_mins | nb 01 |
| `minute_streams_cycle_g.parquet` | 26.3 M × 8 | participant-minute | see 1.2 | nb 01 |
| `minute_streams_cycle_h.parquet` | 26.2 M × 8 | participant-minute | see 1.2 | nb 01 |
| `feature_set_0.parquet` | 4,603 × 14 | participant (index SEQN) | `split` + 12 features + target | nb 03 |
| `feature_set_a.parquet` | 4,575 × 17 | participant | `split` + 15 features + target | nb 03 |
| `feature_set_b.parquet` | 4,575 × 39 | participant | `split` + 37 features + target | nb 03 |
| `selected_features.json` | – | – | chosen subset + all strategy subsets + CV scores per set | nb 04 |
| `cv_results_summary.parquet` | 9 × 7 | set × model | CV ROC-AUC mean/std, best params, F1 threshold | nb 05 |
| `oof_predictions.parquet` | 32,913 × 6 | participant × set × model | SEQN, feature_set, model, y_true, y_proba, y_pred (out-of-fold on train) | nb 05 |
| `test_predictions.parquet` | 8,262 × 6 | participant × set × model | same, on the 918 test rows | nb 05 |

Cohort facts (`clean_cohort_base`):
- cycle: 2,311 (2011–12) / 2,292 (2013–14); sex: 2,229 male / 2,374 female
- age mean 49.4 (SD 17.5), range 20–80
- race: 1→520, 2→452, 3→1,927, 4→1,018, 6→568, 7→118
- smoking: never 2,607, former 1,077, current 919 (missing SMQ → "never", see section 9)
- `WTSAF2YR == 0`: 422 people (outside the official fasting subsample)
- `smoking_status` is derived: never = default; former = SMQ020==1 & SMQ040==3; current = SMQ020==1 & SMQ040∈{1,2}

**Train/test split:** stratified 80/20, seed 42, made in notebook 03 and stored as the `split` column. Set A/B: **3,657 train / 918 test**, prevalence 0.432 / 0.429. Everyone downstream must use this column; never re-split.

---

## 6. From minutes to a "typical day" (`src/features/minute_loader.py`)

1. Sort by SEQN, day; number rows within each (SEQN, day) → minute index 0–1439.
2. Keep only days with **exactly 1,440 rows** (this automatically drops partial days 1 and 9). Keep participants with ≥ 3 such days → 4,575.
3. MIMS is set to NaN when the minute is non-wear/unknown (`PAXPREDM` 3/4) or MIMS < 0 (the −0.01 code). Sleep-wear minutes are **kept**.
4. **Average over days minute-by-minute** → one 1,440-value MIMS profile per person; gaps are linearly interpolated, remaining NaN → 0.
5. Also builds `wake_wear` and `sleep_wear` profiles (fraction of days that minute was wake/sleep wear) and `dailymims_k` (mean MIMS of complete day k).

Result: a wide table indexed by SEQN with MultiIndex columns `(signal, minute)`. `PAXFLGSM` and the wear-minute threshold are **not** applied here.

Important consequence: all features in section 7 are computed on this **averaged** profile, not per day and then averaged (proposal eq. 4). Averaging smooths the curve, so bout and break counts describe the "typical day", not real behaviour on any day.

---

## 7. Every feature (`src/features/build_features.py`)

Stats below: mean (SD) over 4,575 people, mean in MetS=1 vs MetS=0, and Pearson r with the label.

### Set 0 — demographics (12 features, `build_demographic_features`)
| Feature | Definition | Mean | MetS 1 vs 0 | r |
|---|---|---|---|---|
| `age` | RIDAGEYR | 49.4 (17.5) | 57.6 vs 43.1 | **0.41** |
| `female` | RIAGENDR == 2 | 0.52 | 0.51 vs 0.52 | −0.01 |
| `cycle_2013_2014` | survey wave | 0.50 | | 0.01 |
| `race_1 … race_7` | one-hot RIDRETH3 (all 6 levels kept) | | race_6 (Asian) 0.09 vs 0.15 | race_6 −0.10 |
| `smoking_current/former/never` | one-hot | | former 0.29 vs 0.19 | former 0.12 |

### Set A = Set 0 + basic activity (3 features, `calculate_basic_summaries`)
| Feature | Definition | Mean | MetS 1 vs 0 | r |
|---|---|---|---|---|
| `mean_daily_mims` | mean of the typical-day MIMS profile | 9.44 (2.93) | 8.60 vs 10.08 | **−0.25** |
| `wake_wear_min` | Σ over minutes of fraction-of-days in wake wear | 829 (200) | same | 0.00 |
| `sleep_wear_min` | same for sleep wear | 431 (142) | 455 vs 412 | 0.15 |

### Set B = Set A + engineered (22 features)
Thresholds: `SEDENTARY_MIMS = 10.5`, `HIGH_MIMS = 20.0` — **marked "ASSUMPTION" in the code**, not validated.

| Group | Feature | Definition | Mean | r |
|---|---|---|---|---|
| Intensity | `intensity_gradient` | slope of log10(minutes in MIMS band) vs log10(band midpoint), 8 bands 0–1–2–4–8–16–32–64–∞ | −0.08 | 0.00 |
| Sedentary | `sedentary_fraction` | share of the 1,440 minutes with MIMS < 10.5 (**includes sleep**) | 0.58 | 0.23 |
| | `sedentary_bouts_30min` | runs of ≥ 30 sedentary minutes | 3.7 | 0.17 |
| | `sedentary_breaks_per_hour` | sedentary→active transitions per sedentary hour | 6.2 | −0.07 |
| Rhythm | `relative_amplitude` | (M10 − L5)/(M10 + L5), M10 = most active 600-min window, L5 = least active 300-min window | 0.81 | −0.08 |
| | `day_to_day_cv_mims` | SD/mean of per-day mean MIMS | 0.20 | −0.10 |
| Extended | `mims_q1..q4` | mean MIMS in each 6-h quarter (00–06, 06–12, 12–18, 18–24) | 2.7 / 11.3 / 13.5 / 10.2 | q3 −0.23, q4 −0.24 |
| | `mims_median`, `mims_p90` | median and 90th percentile of the profile | 9.6, 18.2 | −0.22, **−0.26** |
| | `min_high_intensity` | minutes with MIMS ≥ 20 | 135 | −0.25 |
| | `longest_active_bout` / `longest_sedentary_bout` | longest run ≥ / < 10.5 | 135 / 359 | −0.18 / 0.08 |
| | `activity_entropy` | normalised Shannon entropy of the profile (1 = perfectly spread) | 0.95 | 0.00 |
| Unsupervised | `pca_score_1..3` | PCA on log10(MIMS+1) 1,440-dim profiles, **fitted on train ids only** | 0 ± 5 | −0.16, −0.11, 0.07 |
| | `phenotype_1..3` | k-means (k = 4, fixed) on the same matrix, train-only fit; phenotype_0 is the reference | | see below |

K-means phenotypes (count, MetS rate): 0 → 586 (60%), 1 → 810 (34%), 2 → 1,813 (39%), 3 → 1,366 (47%). The cluster carries real signal.

Not computed (no step data): mean steps ×5 algorithms, peak 1/30-min cadence, minutes ≥ 100/130 steps/min, algorithm disagreement CV, day-to-day CV of steps, activity counts. Also missing vs proposal: interdaily stability (IS), intradaily variability (IV), peak-activity time (sin/cos), weekday–weekend difference, active bouts ≥ 10 min, mean sedentary bout length.

Strongest single activity signals: `mims_p90`, `mean_daily_mims`, `min_high_intensity`, `mims_q4`, `sedentary_fraction` (|r| 0.23–0.26). Age dominates overall (r 0.41).

---

## 8. Feature selection (`selected_features.json`, notebook 04)

Pipeline per set, fitted on the 3,657 training rows only: drop near-constant (≥ 99% one value) → drop one of each pair with |r| > 0.9 → candidate subsets from **filter** (MI + ANOVA, BH-corrected), **tree** (RF+GB importance, 90% cumulative), **L1** logistic, **RFECV**, **consensus** (≥ 2 votes). Strategies are compared with 5-fold × 2-repeat CV with selection redone inside each fold; the best is picked with the one-standard-error rule.

| Set | Strategy chosen | Features | CV ROC-AUC | Jaccard stability |
|---|---|---|---|---|
| Set 0 | RFECV | age, race_6, smoking_current | 0.739 | 0.72 |
| Set A | consensus | age, race_3, race_6, smoking_never, mean_daily_mims, wake_wear_min, sleep_wear_min | 0.753 | 0.76 |
| Set B | RFECV | age, mims_q1, mims_q2, pca_score_3 | 0.751 | 0.50 |

Collinear drops in Set B: `mean_daily_mims` (kept `mims_p90`), `mims_median` (kept `sedentary_fraction`). Set B's subset is unstable (Jaccard 0.50, 4.7 ± 2.6 features per fold): activity features are largely interchangeable.

---

## 9. Known issues and open work (read before changing anything)

| # | Severity | Issue | Evidence | Fix |
|---|---|---|---|---|
| 1 | **High** | Wear filter uses `PAXAISMD` (80 Hz samples in idle sleep mode), not wake-wear minutes. `mean_daily_wear_mins` is therefore meaningless, and partial days pass. | CDC codebook; 96% have 9 "valid" days; in Set A 454 people average < 600 wake-wear min/day, 178 < 300, 9 have zero wear and 10 have `mean_daily_mims == 0`. | Use `PAXWWMD ≥ 600` per day, exclude `PAXDAYD` 1 and 9 (or rely on the 1,440-row rule), recount; re-run nb 01 → 06. Expect cohort < 4,603. |
| 2 | Medium | Minute loader does not apply a per-day wear threshold or `PAXFLGSM`; sleep minutes are included in all features. | `minute_loader.py` | Use only days with ≥ 600 wake-wear min; compute wake-only features; drop flagged minutes. |
| 3 | Medium | Features are computed on the averaged typical day, not per day then averaged. | `minute_stream_to_profiles` | Compute per day, then average (proposal eq. 4). |
| 4 | Medium | `SEDENTARY_MIMS = 10.5`, `HIGH_MIMS = 20` are unvalidated guesses. | code comments | Cite a wrist-MIMS cut-point study or use training-set tertiles as the proposal said. |
| 5 | Low | Cholesterol medicine (`BPQ100D`) counts for both TG and HDL, inflating prevalence (43% vs ~35%). | `labels.py` | Count it once, or only for TG; report sensitivity. |
| 6 | Low | Male waist uses `> 102`, proposal says `≥ 102`. | `labels.py` | `>=`. |
| 7 | Low | Missing SMQ → "never" smoker. | `prepare_handover.py` | Add an "unknown" level. |
| 8 | Low | NaN lab values silently count as normal. | `labels.py` | Drop rows with any NaN component. |
| 9 | Scope | No education / income features; k-means k fixed at 4 (proposal: silhouette 2–6); IS/IV/peak time/weekday features missing. | | Add from DEMO / minute data. |
| 10 | Scope | Only LR, RF, GB trained; brief requires ≥ 5 algorithms. | README | Add KNN, SVM, NB, LDA, DT in nb 05. |

Changing anything in sections 2–6 changes the cohort and therefore the split. Re-run notebooks in order 01 → 06; notebook 06 asserts it reproduces notebook 05's test predictions.

---

## 10. Quick-start snippets

```python
import pandas as pd
cohort = pd.read_parquet("data/processed/clean_cohort_base.parquet")
b = pd.read_parquet("data/processed/feature_set_b.parquet")           # index = SEQN
train, test = b[b.split == "train"], b[b.split == "test"]
X_train = train.drop(columns=["split", "metabolic_syndrome_target"])
y_train = train["metabolic_syndrome_target"]

# One participant's minutes (read only needed columns; file is large)
m = pd.read_parquet("data/processed/minute_streams_cycle_g.parquet",
                    columns=["SEQN", "PAXDAYM", "PAXMTSM", "PAXPREDM"],
                    filters=[("SEQN", "==", 62161.0)])

# Typical-day profiles exactly as notebook 03 builds them
from src.features.minute_loader import load_minute_profiles
profiles, n_days = load_minute_profiles()          # needs a lot of RAM

# Selected features for a set
from src.features.select_features import load_selected_features
cols = load_selected_features("Set B", available_columns=X_train.columns)
```

Tests: `python -m pytest tests -q` (includes `test_data_leakage.py`, which guards the quarantine rules).
