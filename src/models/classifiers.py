"""The nine classifiers (eight from scikit-learn + XGBoost), their GridSearchCV grids, and a majority baseline.

Grid keys use the "clf__" prefix because the classifier is the pipeline step named "clf".
Models that support it use class_weight="balanced" (the classes are 55 / 45).
"""

from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

MODELS = {
    "Logistic Regression": (
        LogisticRegression(solver="saga", max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100], "clf__l1_ratio": [0.0, 0.5, 1.0]}),
    "Linear Discriminant Analysis": (
        LinearDiscriminantAnalysis(solver="lsqr"),
        {"clf__shrinkage": [None, "auto", 0.1, 0.3, 0.5, 0.7, 0.9]}),
    "k-Nearest Neighbours": (
        KNeighborsClassifier(),
        {"clf__n_neighbors": [5, 11, 21, 31, 41, 51], "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]}),
    "Support Vector Machine": (
        SVC(class_weight="balanced", random_state=RANDOM_STATE),
        [{"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1]},
         {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]}]),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__max_depth": [3, 4, 6, 8, 12], "clf__min_samples_leaf": [5, 10, 20, 50],
         "clf__criterion": ["gini", "entropy"]}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=1, random_state=RANDOM_STATE),
        {"clf__max_depth": [None, 8, 16], "clf__min_samples_leaf": [1, 5, 10], "clf__max_features": ["sqrt", 0.3]}),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__learning_rate": [0.05, 0.1], "clf__n_estimators": [100, 300], "clf__max_depth": [2, 3],
         "clf__subsample": [0.7, 1.0]}),
    "Gaussian Naive Bayes": (
        GaussianNB(),
        {"clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]}),
    # XGBoost: regularised gradient boosting (L1/L2 on leaf weights, column subsampling, histogram splits)
    "XGBoost": (
        XGBClassifier(n_estimators=300, tree_method="hist", eval_metric="logloss", n_jobs=1,
                      random_state=RANDOM_STATE),
        {"clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3, 4], "clf__min_child_weight": [1, 5],
         "clf__subsample": [0.8, 1.0], "clf__colsample_bytree": [0.6, 1.0], "clf__reg_lambda": [1, 10]}),
}
MODEL_NAMES = list(MODELS)
SHORT = {"Logistic Regression": "LR", "Linear Discriminant Analysis": "LDA", "k-Nearest Neighbours": "kNN",
         "Support Vector Machine": "SVM", "Decision Tree": "DT", "Random Forest": "RF",
         "Gradient Boosting": "GB", "Gaussian Naive Bayes": "GNB", "XGBoost": "XGB", "Majority baseline": "Base"}


def baseline_model() -> DummyClassifier:
    return DummyClassifier(strategy="prior")
