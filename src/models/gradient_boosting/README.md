# Gradient Boosting (GB)

**Family:** Ensemble (boosting)

## How it works
Adds small trees one at a time; each new tree fixes the errors of the trees before it. `learning_rate` scales each tree's contribution, `n_estimators` is the number of trees, `max_depth` their size and `subsample` the share of people each tree sees.

## Why we use it
Boosting ensemble: usually the strongest classical model on table data.

| Strengths | Weaknesses |
|---|---|
| High accuracy on tabular data, captures interactions. | Can overfit with too many or too deep trees; no class_weight option; slower to train. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- Defaults apart from the tuned settings

## Hyperparameter grid (16 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `learning_rate` | 0.05, 0.1 |
| `n_estimators` | 100, 300 |
| `max_depth` | 2, 3 |
| `subsample` | 0.7, 1.0 |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `learning_rate` = 0.05, `max_depth` = 2, `n_estimators` = 100, `subsample` = 0.7

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.738 ± 0.014 |
| Set A | 0.753 ± 0.016 |
| Set B | 0.753 ± 0.013 |

**Test set, Set B** (F1-optimal threshold 0.314): ROC-AUC 0.809 [0.779, 0.840],
PR-AUC 0.768, accuracy 0.686, precision 0.600,
recall 0.891, F1 0.717, balanced accuracy 0.705, Brier 0.180.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
