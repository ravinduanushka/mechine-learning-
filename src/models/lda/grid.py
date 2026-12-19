"""Linear Discriminant Analysis: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = {"clf__shrinkage": [None, "auto", 0.1, 0.3, 0.5, 0.7, 0.9]}

VALIDATION_CURVE = {"param": "clf__shrinkage", "values": [0.0, 0.1, 0.3, 0.5, 0.7, 0.9], "log_x": False}
