"""Write and execute the six project notebooks (in order; each one saves its tables and figures).

Run:  python -m src.pipeline.make_notebooks          (about 20-30 minutes)
      python -m src.pipeline.make_notebooks 04 06    (only some notebooks)
"""

from __future__ import annotations

import sys

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from src.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = code("import json, pandas as pd\nfrom IPython.display import Image, display\n"
             "from src.config import FIGURES, PROCESSED, TABLES\npd.set_option('display.precision', 3)\n"
             "pd.set_option('display.max_rows', 80)\nshow = lambda f: display(Image(FIGURES / f))")

NOTEBOOKS = {
    "01_data_cohort_quality": [
        md("# 01 · Data, cohort and data quality\n\n"
           "**Question:** can we predict metabolic syndrome (MetS) from information that does not need a blood test?\n\n"
           "**Data:** NHANES 2011-2012 and 2013-2014, adults with wrist-accelerometer data in the fasting "
           "subsample. **Label:** harmonised MetS = 3 or more of 5 criteria (waist, triglycerides, HDL, blood "
           "pressure, fasting glucose; people on treatment count as meeting the criterion)."),
        SETUP,
        md("## 1. Build the dataset\n`data_stage.run()` selects the cohort, computes the label, builds the 27 "
           "features and makes a stratified 80 / 20 train-test split (seed 42)."),
        code("from src.pipeline import data_stage\ndata = data_stage.run()\ndata.head()"),
        md("## 2. Cohort selection (attrition)"),
        code("pd.read_csv(TABLES / 'cohort_attrition.csv')"),
        md("## 3. Data quality\n### Missing values\nMissing values are imputed inside the model pipeline with "
           "training-fold medians (numeric) or the most frequent level (categorical)."),
        code("from src.analysis import quality\nquality.missing_values()"),
        md("### Duplicates and train / test overlap"),
        code("quality.duplicates()"),
        md("### Outliers (IQR rule)\nValues outside Q1 − 1.5·IQR and Q3 + 1.5·IQR. Notebook 05 tests whether "
           "capping them changes the model."),
        code("quality.outliers().head(12)"),
        code("show('f01_outliers_iqr.png')"),
        md("### Categorical levels"),
        code("quality.categorical_levels()"),
    ],
    "02_eda": [
        md("# 02 · Exploratory data analysis\nTraining set only (2,960 people), so the test set stays unseen."),
        SETUP,
        code("from src.analysis import eda\neda.feature_overview()"),
        md("## 1. Class balance and prevalence"),
        code("eda.class_balance_and_prevalence()"),
        code("show('f02_class_balance_prevalence.png')"),
        md("## 2. The five label criteria\nThese lab and examination values define the label; the lab values "
           "are never used as features."),
        code("eda.label_criteria()"),
        code("show('f03_label_criteria.png')"),
        md("## 3. Numeric features by class\nMann-Whitney U test, Bonferroni-corrected; effect = rank-biserial "
           "correlation (−1 to 1)."),
        code("eda.numeric_by_class()"),
        code("show('f04_numeric_by_class.png')"),
        md("## 4. Yes / no and categorical features (chi-squared test)"),
        code("eda.binary_and_categorical_by_class()"),
        code("show('f05_binary_by_class.png')"),
        md("## 5. Correlations between features"),
        code("eda.correlations()"),
        code("show('f06_correlation_heatmap.png')"),
        md("## 6. 24-hour activity profile from the wrist accelerometer"),
        code("eda.activity_profile().T"),
        code("show('f07_activity_profile.png')"),
    ],
    "03_feature_engineering_selection": [
        md("# 03 · Feature engineering and feature selection\n\n"
           "* **Feature engineering:** blood-pressure summaries (mean of up to 4 readings, pulse pressure, mean "
           "arterial pressure, high-or-treated flag), resting pulse, self-reported BMI, diet nutrients per "
           "1000 kcal, and wrist-accelerometer summaries.\n"
           "* **Unsupervised learning:** PCA and k-means on the 24-hour activity profile.\n"
           "* **Feature selection:** correlation filter, mutual information, L1 (lasso) and recursive feature "
           "elimination. Everything is fitted on the training set only."),
        SETUP,
        code("import inspect\nfrom src.features import final_features\nprint(inspect.getsource(final_features.blood_pressure))"),
        md("## 1. PCA of the 24-hour activity profile"),
        code("from src.analysis import feature_analysis as fa\nfa.pca_profiles()"),
        code("show('f08_pca_profiles.png')"),
        md("## 2. k-means activity phenotypes (k chosen by silhouette)"),
        code("fa.kmeans_phenotypes()"),
        code("show('f09_kmeans_phenotypes.png')"),
        md("Notebook 05 tests whether these PCA scores, k-means phenotypes, intensity tertiles and 18 other "
           "accelerometer features improve the model."),
        md("## 3. Correlation filter (|r| > 0.9)"),
        code("fa.correlation_check()"),
        md("## 4. Mutual information"),
        code("fa.mutual_information().head(15)"),
        code("show('f11_mutual_information.png')"),
        md("## 5. L1 selection and recursive feature elimination (RFECV)"),
        code("fa.l1_and_rfe()"),
        code("show('f12_rfecv.png')"),
    ],
    "04_model_training": [
        md("# 04 · Model training\n\nNine classifiers (eight from scikit-learn and XGBoost) and a majority baseline. Each one is tuned with "
           "`GridSearchCV` (stratified 5-fold, ROC-AUC) on the training set. Preprocessing (imputation, scaling, "
           "one-hot encoding) is fitted inside every fold. The decision threshold is the one with the best "
           "accuracy on out-of-fold training predictions; the test set is not used here."),
        SETUP,
        code("from src.models.classifiers import MODELS\npd.DataFrame([(m, type(c).__name__, str(g)) for m, (c, g) in MODELS.items()],\n"
             "             columns=['model', 'estimator', 'grid'])"),
        md("## 1. Tune and fit"),
        code("from src.pipeline import train_stage\ncv = train_stage.run()\ncv"),
        md("## 2. Spread of cross-validation scores (5-fold × 10)"),
        code("from src.analysis import experiments as ex\nex.repeated_cv()"),
        code("show('f14_repeated_cv.png')"),
        md("## 3. Validation curves (bias / variance for one hyperparameter)"),
        code("vc = ex.validation_curves()"),
        code("show('f15_validation_curves.png')"),
        md("## 4. Learning curves"),
        code("ex.learning_curves().pivot(index='n_train', columns='model', values='val_auc')"),
        code("show('f16_learning_curves.png')"),
    ],
    "05_experiments": [
        md("# 05 · Experiments\nAll on the training set with cross-validation, except where marked."),
        SETUP,
        code("from src.analysis import experiments as ex, feature_analysis as fa, quality"),
        md("## E1. Feature-group ablation\nCV ROC-AUC lost when one group of features is removed."),
        code("fa.group_ablation()"),
        code("show('f13_group_ablation.png')"),
        md("## E2. Do extra accelerometer features help?\nFinal features vs final + engineered activity "
           "features, intensity tertiles (fitted in each fold) and PCA + k-means phenotypes (fitted in each fold)."),
        code("fa.activity_feature_test()"),
        code("show('f10_activity_feature_test.png')"),
        md("## E3. Class imbalance: none vs class weights vs SMOTE\nSMOTE runs inside each training fold only."),
        code("ex.class_imbalance()"),
        md("## E4. Outlier capping"),
        code("quality.outlier_effect()"),
        md("## E5. NHANES survey weights"),
        code("ex.survey_weights()"),
        md("## E6. Cross-cycle validation (train on one NHANES cycle, test on the other)"),
        code("ex.cross_cycle()"),
        code("show('f17_cross_cycle.png')"),
    ],
    "06_evaluation": [
        md("# 06 · Evaluation on the held-out test set (741 people)\n\nThe best model is the one with the highest "
           "**training** CV ROC-AUC. 95% confidence intervals come from 1,000 bootstrap resamples."),
        SETUP,
        code("from src.pipeline import evaluate_stage\nbest = evaluate_stage.run()"),
        code("pd.read_csv(TABLES / 'model_performance.csv', index_col=0)"),
        code("for f in ['f20_roc_pr_curves', 'f21_test_accuracy', 'f22_test_roc_auc', 'f23_confusion_matrix_best',\n"
             "          'f24_calibration', 'f27_overfitting_check']:\n    show(f + '.png')"),
        md("## Best model vs the others (DeLong test)"),
        code("pd.read_csv(TABLES / 'delong_tests.csv')"),
        md("## Threshold choice"),
        code("from src.analysis import experiments as ex\nex.threshold_effect().pivot(index='model', columns='threshold_type', values='accuracy')"),
        code("show('f18_threshold_effect.png')"),
        md("## Feature importance"),
        code("display(pd.read_csv(TABLES / 'feature_group_importance.csv', index_col=0))\n"
             "show('f26_group_importance.png'); show('f25_permutation_importance.png')"),
        code("pd.read_csv(TABLES / 'feature_importance_lr_odds_ratios.csv', index_col=0).sort_values('odds_ratio')"),
        md("## SHAP explanations\nSHAP splits each prediction into one contribution per feature (log-odds); the "
           "contributions add up to the prediction. Exact explainers: linear for LR, tree for XGBoost. "
           "In the beeswarm plot each dot is one test participant: red = high value of the feature, "
           "right of zero = pushes the risk up."),
        code("from src.analysis import explain\nexplain.shap_analysis().head(15)"),
        code("display(pd.read_csv(TABLES / 'shap_group_importance.csv', index_col=0))\n"
             "show('f29_shap_beeswarm_xgboost.png'); show('f30_shap_group_importance.png')"),
        md("### One person explained"),
        code("show('f31_shap_one_person.png')"),
        md("## Decision curve analysis\nNet benefit = TP/n − FP/n · pt / (1 − pt), where pt is the risk at which a "
           "blood test would be ordered. The model is useful where its curve is above both *test everyone* "
           "and *test no one*."),
        code("from src.analysis import decision_curve as dca\ndca.decision_curve()"),
        code("show('f32_decision_curve.png')"),
        md("## The model as a first step before a blood test\nThresholds are chosen on out-of-fold **training** "
           "predictions so that 80 / 90 / 95% of MetS cases would still be sent for a blood test; the table shows "
           "what happens on the test set, per 100 people."),
        code("dca.blood_test_triage()"),
        code("show('f33_blood_test_triage.png')"),
        md("## Error analysis: who does the model miss?"),
        code("ex.error_analysis()"),
        code("show('f19_error_analysis.png')"),
        md("## From Set 0 to the final feature set\nTest ROC-AUC of logistic regression and gradient boosting for "
           "every feature set we tried. Earlier rows are results of the earlier project versions (kept in "
           "`feature_set_history_earlier.csv`); the final row is this run. The last row (waist and cholesterol / "
           "diabetes medication added) reached about 86% accuracy but was not used, because those features are "
           "label criteria themselves."),
        code("ex.feature_set_history()"),
        code("show('f28_feature_set_history.png')"),
        md("## Limitation\nBlood pressure (the readings, BP medication and the high-or-treated flag) is one of the "
           "five label criteria, so part of the gain over the questionnaire-only model (about 79% accuracy) comes "
           "from the label itself. Waist, triglycerides, HDL, glucose and their medicines are not used. Of the "
           "wrist-watch features, only total activity, wear time and resting pulse added to training CV ROC-AUC; "
           "the engineered activity features, tertiles and PCA / k-means phenotypes repeat the same signal "
           "(notebook 05, E2)."),
    ],
}


def run(only=None) -> None:
    for name, cells in NOTEBOOKS.items():
        if only and name[:2] not in only:
            continue
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        print("running", name, flush=True)
        ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
        path = ROOT / "notebooks" / f"{name}.ipynb"
        path.parent.mkdir(exist_ok=True)
        nbf.write(nb, path)


if __name__ == "__main__":
    run(sys.argv[1:] or None)
