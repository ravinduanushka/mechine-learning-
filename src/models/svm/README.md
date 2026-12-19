# Support Vector Machine (SVM)

**Family:** Kernel

## How it works
Finds the boundary with the widest margin between the classes. The `rbf` kernel lets the boundary curve; `gamma` sets how wiggly it can be and `C` trades margin width against training errors.

## Why we use it
A strong kernel method: tests whether a curved boundary beats a straight one.

| Strengths | Weaknesses |
|---|---|
| Works well with many features, flexible through the kernel. | Gives scores, not probabilities (we wrap it in CalibratedClassifierCV); slow on big data. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- `class_weight="balanced"`
- Tuned on decision scores; for probabilities the fitted SVC is wrapped in `CalibratedClassifierCV` (Platt scaling) by `src.models.pipeline.with_probabilities`

## Hyperparameter grid (12 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `kernel` | linear |
| `C` | 0.01, 0.1, 1 |
| `kernel` | rbf |
| `C` | 0.1, 1, 10 |
| `gamma` | scale, 0.01, 0.001 |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `C` = 10, `gamma` = 0.001, `kernel` = rbf

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.744 ± 0.016 |
| Set A | 0.760 ± 0.017 |
| Set B | 0.765 ± 0.014 |

**Test set, Set B** (F1-optimal threshold 0.365): ROC-AUC 0.809 [0.779, 0.839],
PR-AUC 0.747, accuracy 0.707, precision 0.631,
recall 0.828, F1 0.716, balanced accuracy 0.719, Brier 0.178.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
