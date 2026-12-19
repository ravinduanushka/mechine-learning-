"""Logistic Regression: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
              "clf__l1_ratio": [0.0, 0.5, 1.0]}          # L2 / elastic net / L1

VALIDATION_CURVE = {"param": "clf__C", "values": [0.001, 0.01, 0.1, 1, 10, 100], "log_x": True}
