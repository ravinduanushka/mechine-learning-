# k-Nearest Neighbours (kNN)

**Family:** Instance-based

## How it works
Finds the k people in the training data most similar to a new person and takes a vote. `n_neighbors` is k, `weights` decides whether closer people count more, and `p` picks Manhattan (1) or Euclidean (2) distance.

## Why we use it
A non-parametric model with no training phase: tests whether 'similar people have similar risk'.

| Strengths | Weaknesses |
|---|---|
| No assumptions about the shape of the boundary. | Needs scaled features, slow on large data, suffers when there are many features. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- Defaults; everything that matters is tuned

## Hyperparameter grid (24 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `n_neighbors` | 5, 11, 21, 31, 41, 51 |
| `weights` | uniform, distance |
| `p` | 1, 2 |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `n_neighbors` = 51, `p` = 2, `weights` = distance

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.724 ± 0.014 |
| Set A | 0.739 ± 0.018 |
| Set B | 0.730 ± 0.013 |

**Test set, Set B** (F1-optimal threshold 0.368): ROC-AUC 0.784 [0.750, 0.816],
PR-AUC 0.724, accuracy 0.656, precision 0.576,
recall 0.870, F1 0.693, balanced accuracy 0.677, Brier 0.192.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
