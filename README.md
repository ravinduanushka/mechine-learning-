# Predicting Metabolic Syndrome — Final Model

EC5203 group project (Team CYLIX, Group 14, University of Ruhuna).

This branch keeps **one feature set** (27 features): wrist-watch activity and resting pulse, questionnaire
answers and blood pressure, chosen on training data only. Every
notebook, figure and table is built for that one set. Earlier feature sets (Set 0 / A / B / C / D), their
experiments and notebooks have been removed; they are still on `main`.

## Result

| | Value |
|---|---|
| Best model (chosen by training CV ROC-AUC) | **Logistic Regression** |
| Test accuracy | **81.2%** |
| Test ROC-AUC | **0.892** (95% CI 0.869–0.915) |
| Precision / Recall / F1 | 0.794 / 0.782 / 0.788 |
| Majority-class baseline accuracy | 55.3% |

All nine models (eight from scikit-learn plus XGBoost), on the same 741 test participants:

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.883 | 0.892 | 0.812 | 0.794 | 0.782 | 0.788 |
| Linear Discriminant Analysis | 0.883 | 0.888 | 0.803 | 0.807 | 0.734 | 0.769 |
| Support Vector Machine | 0.882 | 0.891 | 0.800 | 0.780 | 0.770 | 0.775 |
| Random Forest | 0.879 | 0.889 | 0.798 | 0.791 | 0.743 | 0.766 |
| XGBoost | 0.882 | 0.895 | 0.803 | 0.776 | 0.785 | 0.781 |
| Gradient Boosting | 0.878 | 0.894 | 0.804 | 0.777 | 0.789 | 0.783 |
| k-Nearest Neighbours | 0.871 | 0.879 | 0.798 | 0.758 | 0.804 | 0.780 |
| Decision Tree | 0.858 | 0.864 | 0.795 | 0.769 | 0.773 | 0.771 |
| Gaussian Naive Bayes | 0.853 | 0.860 | 0.768 | 0.756 | 0.710 | 0.732 |

Each threshold is chosen for accuracy on out-of-fold **training** predictions; the test set is used once.
DeLong tests: Logistic Regression's test ROC-AUC does not differ significantly from LDA, SVM, RF, GB or XGBoost
(p > 0.2); it is better than k-NN (p = 0.03), the decision tree and naive Bayes (p < 0.001).
Full tables are in `reports/tables/`.

## Data

- **Source:** NHANES 2011–2012 and 2013–2014.
- **Cohort:** adults aged 20 or over, not pregnant, in the fasting subsample, with all five label components
  measured and at least 3 valid days of wrist-accelerometer wear (≥ 600 waking-wear minutes a day).
  That gives **3,701 people**: 2,960 for training and 741 for testing (stratified 80/20 split, seed 42).
- **Label:** harmonised metabolic syndrome, meaning 3 or more of these 5 criteria:
  - waist ≥ 102 cm (men) or ≥ 88 cm (women);
  - triglycerides ≥ 150 mg/dL, or on treatment;
  - HDL < 40 mg/dL (men) or < 50 mg/dL (women), or on treatment;
  - blood pressure ≥ 130/85, or on medication;
  - fasting glucose ≥ 100 mg/dL, or on diabetes medication.
- **Prevalence:** 44.7%.

## Features (27)

| Group | Features | Source |
|---|---|---|
| Demographics | age, female, race, education, income_poverty_ratio | DEMO |
| Smoking | smoking_status | SMQ |
| Wrist accelerometer | total_mims, wake_wear_min, sleep_wear_min | PAXMIN |
| Resting pulse | resting_pulse | BPX |
| Family history | family_diabetes, family_early_heart | MCQ |
| Diet (24-h recall) | diet_kcal, fiber, sodium (per 1000 kcal), sugar %, protein %, saturated fat % | DR1TOT |
| Self-reported health and weight | self_rated_health, thinks_overweight, self_reported_bmi | HSQ, WHQ |
| Blood pressure | systolic_bp, diastolic_bp, pulse_pressure, mean_arterial_pressure, on_bp_medication, bp_high_or_treated | BPX, BPQ |

**How the features were chosen:**

1. Start from about 270 candidate columns.
2. Remove a group of features at a time while 5-fold × 2 cross-validated ROC-AUC (logistic regression) on the
   **training set** did not fall.
3. Add a candidate group only when it raised that CV ROC-AUC by more than 0.001.

The test set took no part in this.

**What drives the model** (test ROC-AUC lost when a group is shuffled, Logistic Regression):

| Group | Share |
|---|---|
| Blood pressure | 42% |
| Self-reported health and weight (self-rated health, thinks overweight, BMI) | 36% |
| Demographics | 17% |
| Wrist accelerometer | 2.4% |
| Resting pulse | 1.8% |
| Smoking, family history, diet | under 1% each |

### From Set 0 to the final feature set

Test ROC-AUC for every feature set we tried (`reports/tables/feature_set_history.csv`, figure `f28`).
Earlier rows are results of the earlier project versions; the final row is this run.

| Feature set | LR | GB |
|---|---|---|
| Set 0: demographics and smoking | 0.777 | 0.781 |
| Set A: + basic watch activity | 0.802 | 0.803 |
| Set B: + engineered watch features, tertiles, PCA + k-means | 0.814 | 0.809 |
| Set C: Set B + 13 more watch features | 0.816 | 0.814 |
| Set D: Set B + family history, alcohol, diet | 0.814 | 0.812 |
| Set D + clinical BMI (lecturer's advice) | 0.865 | 0.877 |
| Set D + questionnaire and self-reported BMI (no BP) | 0.862 | 0.865 |
| **Final 27 features** | **0.892** | **0.894** |
| Not used: + waist, cholesterol and diabetes medication (31) | 0.939 | 0.944 |

The 31-feature version reached 86% accuracy, but waist and those medicines are label criteria, so it was not used.

### Important limitation

Blood pressure (the readings, BP medication and the high-or-treated flag) is one of the five label criteria:
people on BP medication count as meeting it. Part of the gain over the questionnaire-only model (about 79%
accuracy, ROC-AUC 0.86) therefore comes from the label itself. Waist, triglycerides, HDL, glucose and their
medicines are not used. Of the wrist-watch features, only total activity, wear time and resting pulse added to
training CV ROC-AUC; the engineered activity features, tertiles and PCA / k-means phenotypes repeat the same signal.

### Is the model useful before a blood test?

Decision curve analysis (`f32`): the selected LR has a higher net benefit than "test everyone" or "test no one"
for every threshold probability from 0.10 to 0.60. As a first step before a blood test (`f33`,
`reports/tables/triage_blood_tests.csv`), with thresholds fixed on out-of-fold training predictions:

| Sensitivity target | Blood tests saved per 100 | MetS missed per 100 | Test sensitivity |
|---|---|---|---|
| 80% | 52 | 8.0 | 0.822 |
| 90% | 41 | 3.5 | 0.921 |
| 95% | 33 | 2.3 | 0.949 |

SHAP (`f29`-`f31`): blood pressure, self-reported health and weight, and demographics carry most of the weight;
higher daily MIMS lowers the predicted risk.

## Notebooks

Run them in order. Each one saves its tables to `reports/tables/` and its figures to `reports/figures/`.

| Notebook | Contents | Techniques |
|---|---|---|
| `01_data_cohort_quality` | builds the dataset; cohort attrition; data quality | cohort selection, missing values, duplicates, IQR outliers |
| `02_eda` | training-set exploration | class balance, prevalence by age/sex, label criteria, Mann-Whitney U, chi-squared, Spearman correlations, 24-h activity profile |
| `03_feature_engineering_selection` | how features are built and checked | feature engineering, PCA, k-means (silhouette), correlation filter, mutual information, L1 (lasso), RFECV |
| `04_model_training` | tuning the 9 models | GridSearchCV (stratified 5-fold), leakage-safe pipelines, out-of-fold threshold, repeated CV (5 × 10), validation curves, learning curves |
| `05_experiments` | checks of the design choices | group ablation, extra accelerometer features (tertiles, PCA + k-means inside CV), class imbalance (class weights, SMOTE), outlier capping, survey weights, cross-cycle validation |
| `06_evaluation` | held-out test set | bootstrap 95% CIs, ROC/PR curves, confusion matrix, calibration, DeLong tests, threshold choice, permutation and group importance, LR odds ratios, SHAP (LR and XGBoost), decision curve analysis, blood-test triage, error analysis |

### Main experiment results

| Experiment | Result |
|---|---|
| Repeated CV (5 × 10) | LR 0.881, LDA 0.881, SVM 0.880, RF 0.877, GB 0.876, kNN 0.871, DT 0.853, GNB 0.852 |
| Group ablation (LR) | Removing self-reported health and weight costs 0.040 CV AUC, blood pressure 0.038, demographics 0.011, resting pulse 0.002, watch activity 0.001 |
| Extra accelerometer features | Tertiles, PCA + k-means and 18 engineered activity features change CV AUC by < 0.002 |
| Class imbalance | Class weights / SMOTE raise recall by about 0.03; ROC-AUC unchanged |
| Outlier capping | No change (LR 0.883 → 0.883, GB 0.878 → 0.879) |
| Survey weights | Weighted training changes test ROC-AUC by < 0.005 (GNB −0.03); survey-weighted evaluation is about 0.015 lower |
| Cross-cycle | Train on one cycle, test on the other: ROC-AUC 0.85–0.88, close to the main result |

## Project layout

```
data/raw/nhanes/         NHANES XPT files (downloaded from the CDC if missing)
data/processed/          minute streams (input), final_dataset.parquet, predictions
src/config.py            paths, constants and the 27 features
src/data/                cohort selection and the metabolic-syndrome label
src/features/            accelerometer, questionnaire and examination features; transformers; selectors
src/models/              the nine classifiers (incl. XGBoost) + grids, leakage-safe pipeline
src/evaluation/          metrics, bootstrap CIs, DeLong test, evaluation figures
src/analysis/            data quality, EDA, feature analysis, experiments, SHAP (explain.py), decision curves (decision_curve.py)
src/pipeline/            data_stage -> train_stage -> evaluate_stage; make_notebooks runs notebooks 01-06
notebooks/               01-06 (see above)
reports/tables, reports/figures   outputs (f01-f33)
reports/paper/           discussion report (LaTeX source + PDF)
tests/                   checks on the dataset, split and pipeline
```

## Run

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python -m src.pipeline.make_notebooks
venv\Scripts\python -m pytest -q tests
```

`make_notebooks` builds the data, trains, runs every experiment and evaluates. It takes about 30 minutes;
the first run also reads the 200 MB minute streams. `python -m src.pipeline.run_all` runs only data →
training → evaluation (a few minutes).
