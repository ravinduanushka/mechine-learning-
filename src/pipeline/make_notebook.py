"""Write and run notebooks/final_model.ipynb, which shows the saved data, training and evaluation results.

Run:  python -m src.pipeline.make_notebook
"""

from __future__ import annotations

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from src.config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
CELLS = [
    md("# Predicting metabolic syndrome: final model\n\n"
       "NHANES 2011-2014, adults in the fasting subsample with at least 3 valid days of wrist accelerometry.\n"
       "Target: harmonised metabolic syndrome (3 or more of 5 criteria). This notebook only shows saved results; "
       "rebuild them with `python -m src.pipeline.run_all`."),
    code("import json, pandas as pd\nfrom IPython.display import Image, display\n"
         "from src.config import FEATURE_GROUPS, FIGURES, PROCESSED, TABLES\npd.set_option('display.precision', 3)"),
    md("## 1. Data\nCohort selection (attrition) and the train / test split."),
    code("display(pd.read_csv(TABLES / 'cohort_attrition.csv'))\n"
         "print(json.dumps(json.loads((PROCESSED / 'dataset_info.json').read_text()), indent=2))"),
    md("## 2. Features (31)\nChosen by group selection on training cross-validation only."),
    code("miss = pd.read_csv(TABLES / 'feature_missingness.csv', index_col=0)['missing_%']\n"
         "pd.DataFrame([(g, c, miss[c]) for g, cols in FEATURE_GROUPS.items() for c in cols],\n"
         "             columns=['group', 'feature', 'missing_%'])"),
    md("**Note:** the blood-pressure, waist and medication features overlap with the label definition "
       "(blood pressure, waist, triglyceride/HDL and glucose criteria count people on treatment as positive). "
       "They raise accuracy but mean the model partly re-reads label components. See the README."),
    md("## 3. Training\nGridSearchCV (stratified 5-fold, ROC-AUC) on the training set. The decision threshold "
       "is the one with the best accuracy on out-of-fold training predictions."),
    code("pd.read_csv(TABLES / 'cv_results.csv')"),
    code("display(Image(FIGURES / 'f08_overfitting_check.png'))"),
    md("## 4. Evaluation on the test set (741 people)"),
    code("pd.read_csv(TABLES / 'model_performance.csv', index_col=0)"),
    code("print(json.dumps(json.loads((TABLES / 'best_model.json').read_text()), indent=2))"),
    code("for f in ['f01_roc_pr_curves', 'f02_test_accuracy', 'f03_test_roc_auc', 'f04_confusion_matrix_best', "
         "'f05_calibration']:\n    display(Image(FIGURES / f'{f}.png'))"),
    md("### Best model vs the others (DeLong test on test ROC-AUC)"),
    code("pd.read_csv(TABLES / 'delong_tests.csv')"),
    md("### Feature importance"),
    code("display(pd.read_csv(TABLES / 'feature_group_importance.csv', index_col=0))\n"
         "for f in ['f07_group_importance', 'f06_permutation_importance']:\n    display(Image(FIGURES / f'{f}.png'))"),
    code("pd.read_csv(TABLES / 'feature_importance_lr_odds_ratios.csv', index_col=0).sort_values('odds_ratio')"),
]


def run() -> None:
    nb = nbf.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = ROOT / "notebooks" / "final_model.ipynb"
    path.parent.mkdir(exist_ok=True)
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
    nbf.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    run()
