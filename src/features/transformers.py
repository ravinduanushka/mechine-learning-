"""Data-dependent feature steps that must be fitted inside cross-validation.

Both classes are scikit-learn transformers, so they live inside the model
pipeline and are refitted on every training fold (proposal Figure 3):

* IntensityTertiles   - proposal features 18-20: wake minutes per day in the
                        low / moderate / high MIMS range, with the tertile
                        cut-points learned from the training rows only.
* ActivityPhenotypes  - proposal features 38-41: PC1-PC3 of the 24-h
                        log10(MIMS + 1) profile and a k-means phenotype,
                        both fitted on the training rows only.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


class IntensityTertiles(BaseEstimator, TransformerMixin):
    """Fine MIMS histogram columns -> minutes/day in training-set tertile bands."""

    def fit(self, X, y=None):
        H = np.asarray(X, dtype=float)
        pooled = np.nansum(H, axis=0)
        cum = np.cumsum(pooled) / pooled.sum()
        # bin index where the cumulative share first reaches 1/3 and 2/3
        self.cut_bins_ = (int(np.searchsorted(cum, 1 / 3)), int(np.searchsorted(cum, 2 / 3)))
        self.n_features_in_ = H.shape[1]
        return self

    def transform(self, X):
        H = np.asarray(X, dtype=float)
        a, b = self.cut_bins_
        return np.column_stack([H[:, :a + 1].sum(axis=1),
                                H[:, a + 1:b + 1].sum(axis=1),
                                H[:, b + 1:].sum(axis=1)])

    def get_feature_names_out(self, input_features=None):
        return np.array(["min_low_intensity", "min_moderate_intensity", "min_high_intensity"])


class ActivityPhenotypes(BaseEstimator, TransformerMixin):
    """24 hourly log-MIMS columns -> PC1..PC3 scores + one-hot k-means phenotype."""

    def __init__(self, n_components: int = 3, n_clusters: int = 3, random_state: int = 42):
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        P = np.asarray(X, dtype=float)
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state).fit(P)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10,
                              random_state=self.random_state).fit(P)
        # order clusters by mean activity so labels are stable across folds
        order = np.argsort(self.kmeans_.cluster_centers_.mean(axis=1))
        self.rank_ = np.empty_like(order)
        self.rank_[order] = np.arange(len(order))
        self.n_features_in_ = P.shape[1]
        return self

    def transform(self, X):
        P = np.asarray(X, dtype=float)
        scores = self.pca_.transform(P)
        lab = self.rank_[self.kmeans_.predict(P)]
        onehot = (lab[:, None] == np.arange(1, self.n_clusters)[None, :]).astype(float)
        return np.column_stack([scores, onehot])

    def get_feature_names_out(self, input_features=None):
        pcs = [f"pca_score_{i + 1}" for i in range(self.n_components)]
        # phenotype 0 = least active cluster (reference level)
        return np.array(pcs + [f"phenotype_{k}" for k in range(1, self.n_clusters)])
