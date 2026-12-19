"""Gradient Boosting: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = {"clf__learning_rate": [0.05, 0.1], "clf__n_estimators": [100, 300],
              "clf__max_depth": [2, 3], "clf__subsample": [0.7, 1.0]}

VALIDATION_CURVE = {"param": "clf__n_estimators", "values": [25, 50, 100, 200, 300, 500], "log_x": False}
