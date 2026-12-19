"""k-Nearest Neighbours: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = {"clf__n_neighbors": [5, 11, 21, 31, 41, 51],
              "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]}

VALIDATION_CURVE = {"param": "clf__n_neighbors", "values": [1, 5, 11, 21, 31, 51, 71, 101, 151], "log_x": False}
