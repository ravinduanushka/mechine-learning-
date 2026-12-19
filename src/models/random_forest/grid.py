"""Random Forest: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = {"clf__max_depth": [None, 8, 16], "clf__min_samples_leaf": [1, 5, 10],
              "clf__max_features": ["sqrt", 0.3]}

VALIDATION_CURVE = {"param": "clf__min_samples_leaf", "values": [1, 2, 5, 10, 20, 50], "log_x": False}
