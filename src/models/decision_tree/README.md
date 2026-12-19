# Decision Tree (DT)

**Family:** Tree

## How it works
Asks a series of yes/no questions about the features (for example 'age > 50?') and predicts from the leaf it reaches. `max_depth` limits how many questions, `min_samples_leaf` how few people a leaf may hold, and `criterion` how splits are scored.

## Why we use it
Fully readable as if-then rules, and the building block of RF and GB.

| Strengths | Weaknesses |
|---|---|
| Easy to explain, needs no scaling, captures interactions. | Overfits easily and is unstable: small data changes give a different tree. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- `class_weight="balanced"`

## Hyperparameter grid (40 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `max_depth` | 3, 4, 6, 8, 12 |
| `min_samples_leaf` | 5, 10, 20, 50 |
| `criterion` | gini, entropy |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `criterion` = entropy, `max_depth` = 4, `min_samples_leaf` = 20

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.730 ± 0.018 |
| Set A | 0.734 ± 0.018 |
| Set B | 0.733 ± 0.014 |

**Test set, Set B** (F1-optimal threshold 0.353): ROC-AUC 0.760 [0.728, 0.793],
PR-AUC 0.670, accuracy 0.691, precision 0.613,
recall 0.834, F1 0.707, balanced accuracy 0.705, Brier 0.198.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
