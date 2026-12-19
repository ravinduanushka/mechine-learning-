"""Gaussian Naive Bayes: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = {"clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]}

VALIDATION_CURVE = {"param": "clf__var_smoothing", "values": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2], "log_x": True}
