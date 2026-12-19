# Logistic Regression (LR)

**Family:** Linear

## How it works
Adds up a weighted sum of the features and passes it through the sigmoid to get P(at risk). Trained by minimising log loss with a penalty: `C` sets how strong the penalty is (small C = strong penalty, simpler model) and `l1_ratio` mixes L2 (0), elastic net (0.5) and L1 (1).

## Why we use it
Simple, fast baseline. Its coefficients turn into odds ratios, so it is the easiest model to explain.

| Strengths | Weaknesses |
|---|---|
| Explainable (odds ratios), stable, well calibrated, little overfitting. | Only learns linear effects unless interactions are added by hand. |

## Files
| File | Contents |
|---|---|
| `model.py` | `get_model()`: the unfitted classifier and its fixed settings |
| `grid.py` | `PARAM_GRID` for GridSearchCV and the `VALIDATION_CURVE` sweep |
| `../../../notebooks/04_models/` | the notebook for this model (tuning, overfitting check, validation curve, test results) |

## Fixed settings (not tuned)
- `solver="saga"`: the only solver that supports L1 and elastic net
- `max_iter=5000`: enough iterations for saga to converge
- `class_weight="balanced"`: handles the 45 / 55 class balance

## Hyperparameter grid (18 combinations × 5 folds)
| Hyperparameter | Values tried |
|---|---|
| `C` | 0.001, 0.01, 0.1, 1, 10, 100 |
| `l1_ratio` | 0.0, 0.5, 1.0 |

Tuned with `GridSearchCV`, stratified 5-fold CV, scoring = ROC-AUC, on the training set only.

## Results (from `reports/tables/`)
**Best settings on Set B:** `C` = 0.1, `l1_ratio` = 0.5

| Feature set | CV ROC-AUC (mean ± SD) |
|---|---|
| Set 0 | 0.742 ± 0.013 |
| Set A | 0.760 ± 0.014 |
| Set B | 0.765 ± 0.015 |

**Test set, Set B** (F1-optimal threshold 0.395): ROC-AUC 0.814 [0.783, 0.842],
PR-AUC 0.752, accuracy 0.703, precision 0.621,
recall 0.858, F1 0.721, balanced accuracy 0.718, Brier 0.178.

The seed-42 test split is favourable (for LR, 20 random splits average 0.775 against 0.814 here),
so treat the CV value as the expected performance on new data.
