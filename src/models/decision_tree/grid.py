"""Decision Tree: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = {"clf__max_depth": [3, 4, 6, 8, 12], "clf__min_samples_leaf": [5, 10, 20, 50],
              "clf__criterion": ["gini", "entropy"]}

VALIDATION_CURVE = {"param": "clf__max_depth", "values": [1, 2, 3, 4, 6, 8, 12, 16, 20], "log_x": False}
