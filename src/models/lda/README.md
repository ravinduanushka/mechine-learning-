# Linear Discriminant Analysis (LDA)

**Family:** Linear (generative)

## How it works
Models each class as a Gaussian with a shared covariance matrix and uses Bayes' rule; the boundary between the classes is a straight line (hyperplane). `shrinkage` pulls the covariance estimate towards a simpler one, which helps when features are correlated.

## Why we use it
A second linear model that works in a different way from LR (generative, not discriminative).

| Strengths | Weaknesses |
|---|---|
| Fast, no tuning of a learning rate, handles correlated features with shrinkage. | Assumes Gaussian classes with equal covariance; no class_weight option. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- `solver="lsqr"`: needed to use shrinkage

## Hyperparameter grid (7 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `shrinkage` | None, auto, 0.1, 0.3, 0.5, 0.7, 0.9 |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `shrinkage` = auto

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.742 ± 0.013 |
| Set A | 0.759 ± 0.015 |
| Set B | 0.766 ± 0.014 |

**Test set, Set B** (F1-optimal threshold 0.338): ROC-AUC 0.811 [0.780, 0.840],
PR-AUC 0.756, accuracy 0.703, precision 0.622,
recall 0.855, F1 0.720, balanced accuracy 0.718, Brier 0.177.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
