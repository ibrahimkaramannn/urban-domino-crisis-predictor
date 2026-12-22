"""From-scratch K-Nearest Neighbors (KNN) classifier using Euclidean distance.

Designed for Min-Max normalized feature matrices. Supports both uniform
majority voting (`weighted=False`) and inverse-square distance weighting
(`weighted=True`, w_i = 1 / d_i^2).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


class KNNClassifier:
    """Pure NumPy K-Nearest Neighbors classifier with optional 1/d^2 weighting.

    Args:
        n_neighbors: Number of nearest neighbors (k).
        weighted: If True, weight neighbor votes by 1 / d^2; if False, use
            unweighted majority voting.
        eps: Small numerical stabilizer for exact zero-distance handling.
    """

    def __init__(self, n_neighbors: int = 9, weighted: bool = True, eps: float = 1e-12) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1.")
        self.n_neighbors = n_neighbors
        self.weighted = weighted
        self.eps = eps
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.classes_: np.ndarray = np.array([0, 1], dtype=int)

    def fit(self, X: np.ndarray, y: Sequence[int] | np.ndarray) -> "KNNClassifier":
        """Store normalized training samples and class labels (lazy learner)."""
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y, dtype=int)
        if len(self.X_train_) != len(self.y_train_):
            raise ValueError("X and y must have identical sample counts.")
        self.classes_ = np.unique(self.y_train_)
        return self

    def _euclidean_distances(self, X: np.ndarray) -> np.ndarray:
        """Compute pairwise Euclidean distance matrix between X and X_train_."""
        if self.X_train_ is None:
            raise RuntimeError("KNNClassifier must be fitted before querying distances.")
        X_arr = np.asarray(X, dtype=np.float64)
        # Vectorized ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b (clamped >= 0 for float safety)
        x_sq = np.sum(X_arr ** 2, axis=1, keepdims=True)
        train_sq = np.sum(self.X_train_ ** 2, axis=1, keepdims=True).T
        sq_dists = np.maximum(x_sq + train_sq - 2.0 * (X_arr @ self.X_train_.T), 0.0)
        return np.sqrt(sq_dists)

    def kneighbors(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return distances and indices of the k nearest neighbors for each row in X."""
        dists = self._euclidean_distances(X)
        k = min(self.n_neighbors, dists.shape[1])
        # argpartition is O(N) per query; sort only the top-k indices
        part_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
        row_idx = np.arange(dists.shape[0])[:, None]
        part_dists = dists[row_idx, part_idx]
        order = np.argsort(part_dists, axis=1)
        sorted_indices = part_idx[row_idx, order]
        sorted_dists = part_dists[row_idx, order]
        return sorted_dists, sorted_indices

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Estimate class probabilities via majority or 1/d^2 weighted neighbor voting."""
        if self.y_train_ is None:
            raise RuntimeError("KNNClassifier must be fitted before predict_proba().")
        dists, indices = self.kneighbors(X)
        neighbor_labels = self.y_train_[indices]  # shape (n_query, k)

        n_query = dists.shape[0]
        n_classes = len(self.classes_)
        proba = np.zeros((n_query, n_classes), dtype=np.float64)

        if self.weighted:
            # Handle exact matches (d == 0) cleanly by giving exact-match neighbors all vote mass
            zero_mask = dists <= self.eps
            has_zero = np.any(zero_mask, axis=1)
            weights = np.where(zero_mask, 1.0, 1.0 / np.maximum(dists ** 2, self.eps))
            # For rows that have exact zero-distance neighbors, zero out non-zero neighbors
            weights = np.where(has_zero[:, None], np.where(zero_mask, 1.0, 0.0), weights)
        else:
            weights = np.ones_like(dists, dtype=np.float64)

        total_w = np.sum(weights, axis=1)
        for c_idx, cls in enumerate(self.classes_):
            cls_mask = (neighbor_labels == cls).astype(np.float64)
            proba[:, c_idx] = np.sum(weights * cls_mask, axis=1) / np.maximum(total_w, self.eps)

        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for normalized feature matrix `X`."""
        proba = self.predict_proba(X)
        best_idx = np.argmax(proba, axis=1)
        return self.classes_[best_idx]
