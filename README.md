# Predicting Metabolic Syndrome — Final Model

EC5203 group project (Team CYLIX, Group 14, University of Ruhuna).

This branch keeps **one feature set** (31 features): the one with the highest accuracy we found. Every
notebook, figure and table is built for that one set. Earlier feature sets (Set 0 / A / B / C / D), their
experiments and notebooks have been removed; they are still on `main`.

## Result

| | Value |
|---|---|
| Best model (chosen by training CV ROC-AUC) | **Gradient Boosting** |
| Test accuracy | **85.6%** |
| Test ROC-AUC | **0.944** (95% CI 0.928–0.959) |
| Precision / Recall / F1 | 0.884 / 0.779 / 0.828 |
| Majority-class baseline accuracy | 55.3% |

All eight models, on the same 741 test participants:

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Gradient Boosting | 0.935 | 0.944 | 0.856 | 0.884 | 0.779 | 0.828 |
| Random Forest | 0.933 | 0.939 | 0.850 | 0.840 | 0.822 | 0.831 |
| Logistic Regression | 0.933 | 0.939 | 0.857 | 0.857 | 0.816 | 0.836 |
| Support Vector Machine | 0.932 | 0.938 | 0.852 | 0.862 | 0.795 | 0.827 |
| Linear Discriminant Analysis | 0.931 | 0.936 | 0.854 | 0.891 | 0.767 | 0.825 |
| Decision Tree | 0.922 | 0.932 | 0.858 | 0.840 | 0.843 | 0.842 |
| k-Nearest Neighbours | 0.919 | 0.924 | 0.841 | 0.820 | 0.825 | 0.822 |
| Gaussian Naive Bayes | 0.911 | 0.920 | 0.833 | 0.798 | 0.837 | 0.817 |

Each threshold is chosen for accuracy on out-of-fold **training** predictions; the test set is used once.
DeLong tests: Gradient Boosting's test ROC-AUC does not differ significantly from LR, LDA or SVM (p > 0.05).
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

## Features (31)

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
| Waist | waist_cm, waist_to_height | BMX |
| Medication | on_cholesterol_medication, on_diabetes_medication | BPQ, DIQ |

**How the features were chosen:**

1. Start from about 270 candidate columns.
2. Remove a group of features at a time while 5-fold × 2 cross-validated ROC-AUC (logistic regression) on the
   **training set** did not fall.
3. Add a candidate group only when it raised that CV ROC-AUC by more than 0.001.

The test set took no part in this.

**What drives the model** (test ROC-AUC lost when a group is shuffled, Gradient Boosting):

| Group | Share |
|---|---|
| Medication | 44% |
| Waist | 39% |
| Blood pressure | 16% |
| All other groups | under 1% each |

### Important limitation

Waist, blood pressure (reading or medication), cholesterol medication and diabetes medication are part of the
label definition: people on treatment count as meeting a criterion. These features therefore give the model
direct information about up to four of the five criteria, and they are why accuracy reaches about 86%.
Without them, the best leakage-free model in our tests reached about 79% (ROC-AUC 0.86).
The model also mostly identifies people who are already measured or treated, not undiagnosed people.
The wrist accelerometer adds little once these features are present.

## Notebooks

Run them in order. Each one saves its tables to `reports/tables/` and its figures to `reports/figures/`.

| Notebook | Contents | Techniques |
|---|---|---|
| `01_data_cohort_quality` | builds the dataset; cohort attrition; data quality | cohort selection, missing values, duplicates, IQR outliers |
| `02_eda` | training-set exploration | class balance, prevalence by age/sex, label criteria, Mann-Whitney U, chi-squared, Spearman correlations, 24-h activity profile |
| `03_feature_engineering_selection` | how features are built and checked | feature engineering, PCA, k-means (silhouette), correlation filter, mutual information, L1 (lasso), RFECV |
| `04_model_training` | tuning the 8 models | GridSearchCV (stratified 5-fold), leakage-safe pipelines, out-of-fold threshold, repeated CV (5 × 10), validation curves, learning curves |
| `05_experiments` | checks of the design choices | group ablation, extra accelerometer features (tertiles, PCA + k-means inside CV), class imbalance (class weights, SMOTE), outlier capping, survey weights, cross-cycle validation |
| `06_evaluation` | held-out test set | bootstrap 95% CIs, ROC/PR curves, confusion matrix, calibration, DeLong tests, threshold choice, permutation and group importance, LR odds ratios, error analysis |

### Main experiment results

| Experiment | Result |
|---|---|
| Repeated CV (5 × 10) | GB 0.934, LR 0.933, RF 0.932, SVM 0.932, LDA 0.931, DT 0.920, kNN 0.920, GNB 0.910 |
| Group ablation (LR) | Removing medication costs 0.042 CV AUC, blood pressure 0.020, waist 0.008, every other group < 0.002 |
| Extra accelerometer features | Tertiles, PCA + k-means and 18 engineered activity features change CV AUC by < 0.001 |
| Class imbalance | Class weights / SMOTE raise recall slightly; ROC-AUC unchanged |
| Outlier capping | No change (LR 0.933 → 0.933, GB 0.935 → 0.935) |
| Survey weights | Test ROC-AUC changes by < 0.005 |
| Cross-cycle | Train on one cycle, test on the other: ROC-AUC 0.91–0.94, close to the main result |

## Project layout

```
data/raw/nhanes/         NHANES XPT files (downloaded from the CDC if missing)
data/processed/          minute streams (input), final_dataset.parquet, predictions
src/config.py            paths, constants and the 31 features
src/data/                cohort selection and the metabolic-syndrome label
src/features/            accelerometer, questionnaire and examination features; transformers; selectors
src/models/              the eight classifiers + grids, leakage-safe pipeline
src/evaluation/          metrics, bootstrap CIs, DeLong test, evaluation figures
src/analysis/            data quality, EDA, feature analysis, experiments (used by the notebooks)
src/pipeline/            data_stage -> train_stage -> evaluate_stage; make_notebooks runs notebooks 01-06
notebooks/               01-06 (see above)
reports/tables, reports/figures   outputs (f01-f27)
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
