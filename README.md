# Cardio-Metabolic Risk Prediction from Wearable Accelerometer Data (NHANES 2011–2014)

**Team CYLIX (Group 14) · EC5203 Machine Learning · University of Ruhuna**

An end-to-end, leakage-safe machine-learning pipeline. It predicts **metabolic syndrome (MetS)** from
wrist-worn accelerometer minute data (`PAXMIN`, MIMS units) and basic demographics, for adults in
NHANES 2011–2012 (G) and 2013–2014 (H). It uses classical ML only: no neural networks, and no
waist, BMI, blood-pressure or laboratory values as inputs.

> **Version 2 (branch `feature/end-to-end-pipeline`).** This version rebuilds the project from raw data and
> fixes errors in v1, the progress-evaluation version. v1 results (n = 4,603, AUC 0.761) are superseded.
> See [What changed from v1](#what-changed-from-v1).

---

## Final model: Logistic Regression on Set D, F1-optimal threshold

**Set D** = Set B + family history, alcohol and diet (11 questionnaire answers, none of them part of
the MetS definition). The threshold (τ = 0.404) maximises F1 on out-of-fold **training** predictions.
We chose this setting because it keeps recall high (0.84) while accuracy, precision, F1 and PR-AUC all rise
above the Set B result. A balanced Youden-J threshold raises accuracy further but drops recall to about 0.70.

| Metric | Repeated 5-fold CV, 10 repeats (mean ± SD, training set) | Test set, n = 741 [95 % CI] | Set B test (before) |
|---|---|---|---|
| ROC-AUC | **0.776 ± 0.018** | 0.814 [0.785, 0.844] | 0.814 |
| PR-AUC | 0.706 ± 0.026 | 0.766 [0.721, 0.813] | 0.752 |
| Accuracy | 0.680 ± 0.019 | 0.723 [0.692, 0.757] | 0.703 |
| Precision | 0.603 ± 0.021 | 0.646 [0.602, 0.690] | 0.621 |
| Recall | 0.837 ± 0.044 | 0.843 [0.804, 0.880] | 0.858 |
| F1 | 0.700 ± 0.016 | 0.731 [0.699, 0.766] | 0.721 |
| Balanced accuracy | 0.695 ± 0.017 | 0.735 [0.706, 0.766] | 0.718 |
| Brier (lower is better) | 0.193 ± 0.008 | 0.177 [0.163, 0.188] | 0.178 |

* **The repeated-CV value is the main estimate.** The seed-42 test split is favourable (test AUC is 0.04–0.05
  above repeated CV for every model), so the test column is a held-out confirmation.
* In repeated CV the threshold is re-chosen inside every training fold (inner 3-fold CV), so no
  validation fold is used to pick anything.
* LR, LDA and SVM tie on Set D (repeated-CV AUC 0.776 each). LR is kept because it is the simplest
  and its coefficients read as odds ratios.
* All 8 models, both feature sets and both threshold rules: `reports/tables/e14_final_summary.csv`,
  figure `reports/figures/f18_final_metrics.png`.
* Set D figures: ROC curves with the repeated-CV mean ROC (`f19_roc_set_d.png`), confusion matrices at 0.5
  and at the F1 threshold (`f20`), validation curves (`f21`) and error analysis (`f22`). Set D train − CV gap:
  LR 0.015, LDA 0.017, SVM 0.024; RF 0.163 and k-NN 0.257 overfit (`reports/tables/e15_overfitting_set_d.csv`).
  The final model misses 52 of 331 at-risk test people (28 of 36 aged 20–39, none of 177 aged 60+).

## Headline results (held-out test set, n = 741, Feature Set B)

| Model | ROC-AUC [95 % CI] | PR-AUC | Brier | Recall* | Precision* | F1* |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.814 [0.783, 0.842]** | 0.752 | 0.178 | 0.858 | 0.621 | 0.721 |
| Random Forest | 0.811 [0.782, 0.841] | 0.769 | 0.180 | 0.801 | 0.645 | 0.714 |
| Linear Discriminant Analysis | 0.811 [0.780, 0.840] | 0.756 | 0.177 | 0.855 | 0.622 | 0.720 |
| Support Vector Machine | 0.809 [0.779, 0.839] | 0.747 | 0.178 | 0.828 | 0.631 | 0.716 |
| Gradient Boosting | 0.809 [0.779, 0.840] | 0.768 | 0.180 | 0.891 | 0.600 | 0.717 |
| k-Nearest Neighbours | 0.784 [0.750, 0.816] | 0.724 | 0.192 | 0.870 | 0.576 | 0.693 |
| Decision Tree | 0.760 [0.728, 0.793] | 0.670 | 0.198 | 0.834 | 0.613 | 0.707 |
| Gaussian Naive Bayes | 0.753 [0.717, 0.789] | 0.695 | 0.263 | 0.855 | 0.591 | 0.699 |
| Majority class (baseline) | 0.500 | 0.447 | 0.247 | – | – | – |

\* At each model's F1-optimal threshold, chosen on out-of-fold **training** predictions. CIs come from
1,000 bootstrap resamples.

**Key findings**
* **Wearable data add value beyond demographics.** For LR, test ROC-AUC goes Set 0 → A from 0.777 to 0.802
  (+0.025, DeLong p < 0.001) and Set 0 → B to 0.814 (+0.036, p < 0.001). Set 0 → A is significant for
  7 of 8 models.
* **Simple linear models are as good as ensembles.** LR, LDA, SVM, RF and GB do not differ significantly
  (DeLong p > 0.06). k-NN, DT and GNB are significantly worse.
* **What matters:** age, peak intensity (peak 1-min / 30-min MIMS), time in the low-intensity band, and
  sedentary patterns (bout length, breaks per hour). Timing features and activity phenotypes add nothing (E6).
* **Generalises across survey cycles:** training on one cycle and testing on the other gives
  AUC 0.76–0.79 for LR / LDA / SVM (E5).
* Test AUCs are about 0.05 above 5-fold CV AUCs (~0.765) for every model, a sign of a favourable split. CV,
  test and cross-cycle results are therefore reported together.

## Cohort

| Step | n | MetS prevalence |
|---|---|---|
| All participants with accelerometry | 14,693 | – |
| Adults ≥ 20 y | 9,504 | |
| Not pregnant | 9,399 | |
| In fasting subsample (`WTSAF2YR > 0`) | 4,163 | |
| All 5 label components known | 3,963 | 44.4 % |
| ≥ 3 valid days (≥ 600 wake-wear min, days 2–8) | **3,701** | **44.7 %** |

Split: 2,960 train / 741 test, stratified, seed 42. The exact table is in `reports/tables/cohort_attrition.csv`.

## Feature sets (Set 0 ⊂ A ⊂ B; Set C and Set D each add to Set B; Set E is selected)

| Set | Contents | Model inputs |
|---|---|---|
| Set 0 | age, sex, race/ethnicity, education, income-to-poverty ratio, smoking (incl. unknown), cycle, number of valid days | 16 |
| Set A | + total MIMS/day, wake-wear minutes, sleep-wear minutes | 19 |
| Set B | + intensity distribution (mean, p50, p90, peak 1/30-min, intensity gradient), sedentary behaviour (fraction, bouts, bout length, breaks/h), rhythm (IS, IV, RA, peak hour, day-to-day CV, weekend–weekday), **intensity tertiles** and **PCA + k-means phenotypes** fitted inside CV | 44 |

| Set C | Set B + 13 new activity features (sustained effort, time of day, sleep and rest, age interactions) | 57 |
| Set D | Set B + 11 questionnaire features (family history, alcohol, diet) | 55 |
| Set E | 27 columns kept by group selection on training CV: age, sex, race, education, income, smoking; **watch:** total MIMS, wake- and sleep-wear minutes, resting pulse; family history, diet; self-rated health, thinks overweight, self-reported BMI; blood pressure (mean systolic/diastolic, pulse pressure, MAP, on BP medication, BP ≥ 130/85 or treated) | 35 |

**Test ROC-AUC by feature set** (`reports/tables/test_roc_auc_by_feature_set.csv`; every set is tuned and
scored with the same E1 procedure, and every metric for every set is in
`reports/tables/model_performance_metrics.csv` and `headline_results_Set_*.csv`):

| Model | Set 0 | Set A | Set B | Set C | Set D | Set E |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.777 | 0.802 | 0.814 | 0.816 | 0.814 | 0.892 |
| Linear Discriminant Analysis | 0.778 | 0.801 | 0.811 | 0.815 | 0.811 | 0.888 |
| k-Nearest Neighbours | 0.755 | 0.787 | 0.784 | 0.802 | 0.799 | 0.876 |
| Support Vector Machine | 0.777 | 0.807 | 0.809 | 0.816 | 0.810 | 0.891 |
| Decision Tree | 0.771 | 0.774 | 0.760 | 0.777 | 0.767 | 0.864 |
| Random Forest | 0.778 | 0.802 | 0.811 | 0.813 | 0.814 | 0.888 |
| Gradient Boosting | 0.781 | 0.803 | 0.809 | 0.814 | 0.812 | 0.894 |
| Gaussian Naive Bayes | 0.705 | 0.738 | 0.753 | 0.781 | 0.763 | 0.860 |

On the test set Set C and Set D are not significantly better than Set B for LR, LDA, SVM, RF or GB
(DeLong p > 0.06); Set C helps k-NN (+0.018, p = 0.013) and GNB (+0.027, p < 0.001). Set D beats Set 0 for
every model except the decision tree (DeLong p < 0.01). Set E beats Set B and Set D for all 8 models (+0.07 to +0.10, DeLong p < 10⁻⁶). Figures `f00`, `f02`, `f05` and `f06` show all six sets.

**Set E** (`src/features/clinical_features.py`): groups were added and removed by 5-fold × 2 CV ROC-AUC on the
training data only. Of the watch features, only basic activity and resting pulse raised CV AUC; the other
activity groups repeat the same signal and were dropped. Test results at the F1-optimal threshold
(`headline_results_Set_E.csv`): GB accuracy 0.818, recall 0.834, ROC-AUC 0.894; LR ROC-AUC 0.892, recall 0.891.
Set E contains the label's blood-pressure criterion (`bp_high_or_treated` and the BP readings), one of the
five MetS components, so its gain is partly the label itself. Waist, triglycerides, HDL, glucose and their
medicines are not used.
Set E figures: ROC/PR of all models (`f23_roc_pr_set_e_all_models.png`), confusion matrices at 0.5 and
at the F1 threshold (`f24_confusion_matrices_set_e_top4.png`) and calibration (`f25_calibration_set_e.png`).

All activity features are computed **per valid day** from the minute data and then averaged
(`src/features/minute_features.py`).

## Experiments (proposal Table 5)

| ID | Question | Result |
|---|---|---|
| E1 | 8 classifiers × 6 feature sets (0, A, B, C, D, E) | LR / LDA / SVM best: CV AUC ≈ 0.765 (Set B), 0.767 (Set C), 0.775 (Set D), 0.883 (Set E) |
| E2 | Feature selection: filter, wrapper (RFE), embedded (L1) | RFE-LR with 15 features ≈ all 44 (+0.004); age and peak 1-min MIMS chosen by every method in every fold |
| E3 | Imbalance: none vs class weights vs SMOTE | AUC unchanged; weights / SMOTE raise recall by 0.06–0.15 at τ = 0.5 |
| E4 | Survey-weighted training (`WTSAF2YR`) | no gain (ΔAUC −0.02 to +0.002); weighted evaluation about −0.025 |
| E5 | Cross-cycle transfer | AUC 0.71–0.79 (LR / LDA / SVM 0.76–0.79) |
| E6 | Feature-group ablation (replaces step algorithms: NHANES 2011–14 has no step counts) | sedentary group most useful (−0.006 when removed), then intensity distribution |

## Improvements after lecturer feedback

| ID | Check | Result |
|---|---|---|
| – | Missing values, duplicates, IQR outliers | 4 features with missing values (max 6.9 %); 0 duplicates; capping outliers changes CV AUC by ≤ 0.002 |
| E7 | Train vs CV score | LR / LDA / SVM / GNB gap < 0.02; DT, GB mild (0.04–0.05); RF (0.19) and k-NN (0.27) overfit |
| E8 | Validation curves (LR C, SVM C, tree depth) | LR flat above C = 0.1; tree best at depth 4 |
| E9 | 13 new features (Set C) | helps GNB (+0.022) and k-NN (+0.015); no clear gain for LR / LDA / SVM (≤ +0.002), so LR on Set B is kept |
| E10 | The 47 missed at-risk people | younger (median 38 vs 63 y) and more active; 25 of 36 at-risk adults aged 20–39 are missed, 1 of 177 aged 60+ |
| E11 | Family history, alcohol, diet (Set D = Set B + 11 questionnaire features) | CV AUC +0.007 to +0.016 for 7 of 8 models (LR 0.767 → 0.776); family history gives most of it |
| E12 | Set D tuned and scored on the test set; F1-optimal vs Youden-J threshold | LR Set D (F1): accuracy 0.723, precision 0.646, recall 0.843, F1 0.731; Youden J: accuracy 0.734, recall 0.698 |
| E13 | Repeated 5-fold CV × 10, every metric, thresholds re-chosen in each fold | LR ROC-AUC 0.767 ± 0.020 (Set B), 0.776 ± 0.018 (Set D) |
| E14 | Final summary (repeated CV next to test) | **Final model: LR, Set D, F1-optimal threshold** (table above) |
| E15 | Set D views: ROC, threshold effect, overfitting, validation curves, error analysis | LR: 0.5 → τ 0.40 cuts missed at-risk people 90 → 52 (recall 73% → 84%) for +43 false alarms; train − CV gap 0.015 |

```powershell
python -m src.features.lifestyle_features       # downloads MCQ, ALQ, DR1TOT -> data/processed/lifestyle_features.parquet
python -m src.features.clinical_features        # downloads BPX, BPQ, HSQ, WHQ -> data/processed/clinical_features.parquet (Set E)
python -m src.features.extra_features            # new features -> data/processed/extra_features.parquet
python -m src.pipeline.improvements              # all checks (or --only quality/overfit/curves/features/lifestyle/errors)
python scripts/predict_one.py --seqn 62205       # live demo
python -m src.pipeline.final_evaluation          # E12-E14: Set D test metrics, two thresholds, repeated CV (~16 min)
python -m src.pipeline.set_d_figures             # E15: Set D ROC, confusion, overfitting, validation curves, errors (~7 min)
```

Discussion: `notebooks/07_improvements.ipynb`.

## How to reproduce

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests -q                 # unit tests
python -m src.pipeline.run_all            # data -> train -> experiments -> evaluate (~35 min, 16 cores)
python -m src.pipeline.make_notebooks     # regenerate notebooks
```

`run_all --from train` (or `--only evaluate`) restarts from a later stage. The clinical and `PAXDAY` XPT files
are downloaded from the CDC on first run. The filtered minute streams (`data/processed/minute_streams_cycle_*.parquet`)
are in the repository.

**Notebooks** (all discussion in Markdown, executed):
`notebooks/01_cohort_labels_wear` → `02_eda` → `03_feature_engineering` → `04_model_training` →
`05_experiments` → `06_evaluation_discussion`. `notebooks/CYLIX_end_to_end_colab.ipynb` combines all
six in one notebook that runs on Google Colab.

**Report:** `reports/discussion_report.tex` (Overleaf-ready) with the literature comparison table
`reports/tables/literature_comparison.tex`.

## Repository structure

```
src/data/        cohort.py (cohort + attrition), labels.py (MetS label), load_data.py (CDC downloads)
src/features/    minute_features.py (per-day features from PAXMIN), transformers.py (tertiles, PCA+k-means),
                 feature_sets.py (Set 0/A/B)
src/models/      classifiers.py (8 models + grids), pipeline.py (leakage-safe pipeline, tuning, thresholds)
src/evaluation/  metrics.py (metrics, DeLong), bootstrap.py, plots.py, explainability.py
src/pipeline/    data_stage, train_stage, experiments (E2-E6), evaluate_stage, run_all, make_notebooks
data/processed/  analysis_dataset.parquet (one row per participant), predictions, pipeline_config.json
reports/         tables/*.csv, figures/f00-f10*.png, discussion_report.tex
docs/            ONBOARDING_data_and_features.md
notebooks/archive_v1/   progress-evaluation notebooks (superseded)
```

## What changed from v1

| # | v1 problem | v2 fix |
|---|---|---|
| 1 | Wear time read from `PAXAISMD` (80 Hz samples in idle-sleep mode), partial days 1 and 9 allowed | Wake-wear minutes from `PAXPREDM` + `PAXFLGSM` on days 2–8; matches CDC `PAXWWMD` for 100 % of participants |
| 2 | Missing label components counted as "normal" | Unknown components → participant excluded (proposal §4.2) |
| 3 | No fasting-subsample or pregnancy exclusion | `WTSAF2YR > 0`, `RIDEXPRG != 1` |
| 4 | Features from an averaged "typical day", sleep minutes included | Per-valid-day features on wake minutes, then averaged |
| 5 | Fixed MIMS cut-points for intensity; k-means k fixed at 4 | Training-fold tertiles; k chosen by silhouette on training data (k = 2) |
| 6 | Male waist `> 102`; diastolic 0 treated as a value; missing smoking → "never" | `≥ 102`; 0 → missing; "unknown" level |
| 7 | 3 classifiers (LR, RF, GB) | 8 classifiers + baseline, as in the proposal |
| 8 | No education / income | Added to Set 0 |

## Future directions: MLOps cycle

![MLOps cycle](reports/figures/f11_mlops_cycle.png)

### Production choice
**Logistic regression on Set B.** It is the simplest model in the statistical tie with LDA, SVM, RF and GB, the best calibrated (Brier 0.178) and interpretable. LR on Set A and on Set 0 are kept as fallbacks for devices without minute-level data.

### Decision support
The output is a risk tier, not a yes/no answer:
- Test-set lowest fifth: observed MetS rate 8 %.
- Test-set highest fifth: observed MetS rate 83 %.

The threshold comes from cost trade-offs. Per 1,000 people screened:
- Threshold 0.30 catches 93 % of cases with 317 false alarms.
- Threshold 0.50 catches 76 % with 150 false alarms.

### The loop
Ingest → validate (schema, MIMS range, ≥ 3 valid days) → same versioned feature pipeline → score → refer the high tier for a blood test → results return as labels → monitor → retrain behind a CI quality gate.

**Monitoring covers:**
- Feature drift (PSI)
- Share of users flagged
- Rolling AUC and calibration
- Subgroup recall

**Quality gate:** AUC ≥ 0.78, Brier ≤ 0.19, no subgroup recall drop. The new model runs in shadow first, then is promoted, with rollback through the registry.

**Tooling:** MLflow, DVC, FastAPI + Docker, GitHub Actions, Evidently.

### How new data improves the model
1. Recalibration to local prevalence (cheap; done first).
2. Threshold re-optimisation.
3. Periodic time-weighted refits. E5 shows modest drift: AUC 0.77–0.79 across cycles.
4. Higher-capacity challengers (GB/RF) as the number of labels grows.
5. Active learning: blood tests for uncertain cases (risk 0.4–0.6).
6. A random sample of unflagged users is also tested, so the feedback loop does not bias the labels.
7. Sleep, heart rate and longitudinal outcomes, to predict *future* MetS.

**Prerequisites:**
- Re-derive MIMS from raw consumer-device data.
- A local validation study.
- Consent and data-protection compliance (Sri Lanka PDPA 2022).

**Simulation with existing data:** train on cycle G, then replay cycle H as incoming batches.

## Team

Data engineering (v1): Anushka K.R. · Evaluation (v1): Kasuntha S.M.M. · Group 14, Team CYLIX.
