# Gaussian Naive Bayes (GNB)

**Family:** Probabilistic

## How it works
Uses Bayes' rule and assumes every feature is independent of the others given the class, each with a Gaussian distribution. `var_smoothing` adds a little variance for stability.

## Why we use it
The simplest probabilistic model: a fast lower reference for the others.

| Strengths | Weaknesses |
|---|---|
| Very fast, works with little data. | The independence assumption is false for our correlated activity features, so its probabilities are poorly calibrated. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- Defaults apart from `var_smoothing`

## Hyperparameter grid (5 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `var_smoothing` | 1e-09, 1e-08, 1e-07, 1e-06, 1e-05 |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `var_smoothing` = 1e-05

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.698 ± 0.006 |
| Set A | 0.715 ± 0.020 |
| Set B | 0.703 ± 0.017 |

**Test set, Set B** (F1-optimal threshold 0.051): ROC-AUC 0.753 [0.717, 0.789],
PR-AUC 0.695, accuracy 0.671, precision 0.591,
recall 0.855, F1 0.699, balanced accuracy 0.688, Brier 0.263.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
