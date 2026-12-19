# Random Forest (RF)

**Family:** Ensemble (bagging)

## How it works
Trains 300 trees, each on a bootstrap sample of people and a random subset of features, and averages their votes. Averaging many different trees lowers variance.

## Why we use it
Bagging ensemble: tests whether reducing a tree's variance helps.

| Strengths | Weaknesses |
|---|---|
| Strong out of the box, captures non-linear effects and interactions, robust to outliers. | Harder to explain, larger and slower than the linear models. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- `n_estimators=300`: more trees give a more stable average
- `class_weight="balanced"`
- `n_jobs=1`: parallelism is done by GridSearchCV

## Hyperparameter grid (18 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `max_depth` | None, 8, 16 |
| `min_samples_leaf` | 1, 5, 10 |
| `max_features` | sqrt, 0.3 |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `max_depth` = 16, `max_features` = 0.3, `min_samples_leaf` = 10

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.735 ± 0.017 |
| Set A | 0.753 ± 0.016 |
| Set B | 0.752 ± 0.014 |

**Test set, Set B** (F1-optimal threshold 0.451): ROC-AUC 0.811 [0.782, 0.841],
PR-AUC 0.769, accuracy 0.714, precision 0.645,
recall 0.801, F1 0.714, balanced accuracy 0.722, Brier 0.180.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
