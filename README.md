# Predicting Metabolic Syndrome — Final Model

EC5203 group project (Team CYLIX, Group 14, University of Ruhuna).

This branch keeps **one feature set** (31 features): the one with the highest accuracy we found. It also keeps
the code that builds the data, trains the models and evaluates them. Every earlier feature set, experiment and
notebook has been removed. They are still on `main`.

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

## Project layout

```
data/raw/nhanes/         NHANES XPT files (downloaded from the CDC if missing)
data/processed/          minute streams (input), final_dataset.parquet, predictions
src/config.py            paths, constants and the 31 features
src/data/                cohort selection and the metabolic-syndrome label
src/features/            wrist-accelerometer features, questionnaire / examination features
src/models/              the eight classifiers + grids, leakage-safe pipeline
src/evaluation/          metrics, bootstrap CIs, DeLong test, figures
src/pipeline/            data_stage -> train_stage -> evaluate_stage (run_all runs all three)
notebooks/final_model.ipynb   data, features, training and evaluation results
reports/tables, reports/figures   outputs
tests/                   checks on the dataset, split and pipeline
```

## Run

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python -m src.pipeline.run_all
venv\Scripts\python -m src.pipeline.make_notebook
venv\Scripts\python -m pytest -q tests
```

Notes:
- Training takes about 2 minutes.
- The first data-stage run reads the 200 MB minute streams, which takes several minutes. The result is then
  cached in `data/interim/`.

## Figures

| File | Shows |
|---|---|
| `f01_roc_pr_curves.png` | ROC and precision-recall curves, all models |
| `f02_test_accuracy.png`, `f03_test_roc_auc.png` | test accuracy and ROC-AUC with 95% bootstrap CIs |
| `f04_confusion_matrix_best.png` | confusion matrix of the best model |
| `f05_calibration.png` | calibration curves |
| `f06_permutation_importance.png`, `f07_group_importance.png` | feature importance |
| `f08_overfitting_check.png` | train vs CV vs test ROC-AUC |
