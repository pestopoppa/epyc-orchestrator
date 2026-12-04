"""Deterministic NumPy spherical clustering for cosine-similarity search."""

import numpy as np


class NumpySphericalEmeans:
    """Spherical Lloyd iterations with cosine assignments and unit centroids.

    Inputs are normalized internally. Zero vectors have no cosine direction and
    are rejected. Empty clusters retain their previous unit centroid.
    """

    def __init__(self, n_clusters: int, random_state: int = 42, max_iter: int = 100):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_iter = max_iter

    def fit_predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or not 1 <= self.n_clusters <= len(X) or self.max_iter < 1:
            raise ValueError("Expected a 2D array, valid cluster count, and positive max_iter")
        norms = np.linalg.norm(X, axis=1)
        if not np.all(np.isfinite(X)) or np.any(norms == 0):
            raise ValueError("Embeddings must be finite and nonzero")
        X = X / norms[:, None]
        rng = np.random.default_rng(self.random_state)
        centers = X[rng.choice(len(X), self.n_clusters, replace=False)].copy()
        for _ in range(self.max_iter):
            labels = np.argmax(X @ centers.T, axis=1)
            updated = centers.copy()
            for i in range(self.n_clusters):
                total = X[labels == i].sum(axis=0)
                norm = np.linalg.norm(total)
                if norm > 0:
                    updated[i] = total / norm
            if np.allclose(updated, centers, rtol=0, atol=1e-10):
                centers = updated
                break
            centers = updated
        self.cluster_centers_ = centers
        self.labels_ = np.argmax(X @ centers.T, axis=1)
        return self.labels_
