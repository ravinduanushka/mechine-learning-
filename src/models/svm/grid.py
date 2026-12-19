"""Support Vector Machine: GridSearchCV hyperparameter grid.

Keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
VALIDATION_CURVE is the one hyperparameter swept in the model notebook to show
under- and overfitting (training vs cross-validation ROC-AUC).
"""

PARAM_GRID = [
    {"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1]},
    {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
]

VALIDATION_CURVE = {"param": "clf__C", "values": [0.01, 0.1, 1, 10, 100, 1000], "log_x": True}
