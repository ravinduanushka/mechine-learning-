"""The eight classifiers of proposal Table 4, plus a majority-class lower bound.

Models are returned unfitted; hyperparameter grid keys use the "clf__" prefix
because the classifier is the step named "clf" in the model pipeline.

Class imbalance (main analysis): "balanced" class weights for the models that
accept them (LR, SVM, DT, RF). LDA, k-NN, GB and GNB have no class_weight; the
decision threshold is tuned for F1 on out-of-fold training data for every
model, which handles the mild 55/45 imbalance. Experiment E3 compares no
handling, class weights and SMOTE for all eight.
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

RANDOM_STATE = 42

MODEL_NAMES = [
    "Logistic Regression", "Linear Discriminant Analysis", "k-Nearest Neighbours",
    "Support Vector Machine", "Decision Tree", "Random Forest", "Gradient Boosting",
    "Gaussian Naive Bayes",
]
SHORT = {"Logistic Regression": "LR", "Linear Discriminant Analysis": "LDA",
         "k-Nearest Neighbours": "kNN", "Support Vector Machine": "SVM", "Decision Tree": "DT",
         "Random Forest": "RF", "Gradient Boosting": "GB", "Gaussian Naive Bayes": "GNB",
         "Majority class": "Baseline"}
FAMILY = {"Logistic Regression": "Linear", "Linear Discriminant Analysis": "Linear (generative)",
          "k-Nearest Neighbours": "Instance-based", "Support Vector Machine": "Kernel",
          "Decision Tree": "Tree", "Random Forest": "Ensemble (bagging)",
          "Gradient Boosting": "Ensemble (boosting)", "Gaussian Naive Bayes": "Probabilistic"}
SUPPORTS_CLASS_WEIGHT = {"Logistic Regression", "Support Vector Machine", "Decision Tree", "Random Forest"}


def get_models(class_weight: str | None = "balanced", random_state: int = RANDOM_STATE) -> dict:
    """{name: unfitted classifier}. class_weight=None turns weighting off everywhere."""
    cw = class_weight
    return {
        "Logistic Regression": LogisticRegression(solver="saga", max_iter=5000, class_weight=cw,
                                                  random_state=random_state),
        "Linear Discriminant Analysis": LinearDiscriminantAnalysis(solver="lsqr"),
        "k-Nearest Neighbours": KNeighborsClassifier(),
        # Tuned on decision_function (ROC-AUC needs only a ranking); the final model is
        # wrapped in CalibratedClassifierCV (Platt scaling) for probabilities, see
        # src.models.pipeline.with_probabilities.
        "Support Vector Machine": SVC(class_weight=cw, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(class_weight=cw, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=1,
                                                random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def baseline_model() -> DummyClassifier:
    return DummyClassifier(strategy="prior")


def get_param_grids() -> dict:
    """Hyperparameter grids (proposal Table 4, trimmed to keep runtime reasonable)."""
    return {
        "Logistic Regression": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
                                "clf__l1_ratio": [0.0, 0.5, 1.0]},          # L2 / elastic net / L1
        "Linear Discriminant Analysis": {"clf__shrinkage": [None, "auto", 0.1, 0.3, 0.5, 0.7, 0.9]},
        "k-Nearest Neighbours": {"clf__n_neighbors": [5, 11, 21, 31, 41, 51],
                                 "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]},
        "Support Vector Machine": [
            {"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1]},
            {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
        ],
        "Decision Tree": {"clf__max_depth": [3, 4, 6, 8, 12], "clf__min_samples_leaf": [5, 10, 20, 50],
                          "clf__criterion": ["gini", "entropy"]},
        "Random Forest": {"clf__max_depth": [None, 8, 16], "clf__min_samples_leaf": [1, 5, 10],
                          "clf__max_features": ["sqrt", 0.3]},
        "Gradient Boosting": {"clf__learning_rate": [0.05, 0.1], "clf__n_estimators": [100, 300],
                              "clf__max_depth": [2, 3], "clf__subsample": [0.7, 1.0]},
        "Gaussian Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]},
    }
