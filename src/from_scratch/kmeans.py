"""From-scratch K-Means clustering algorithm using Euclidean distance.

Tracks centroids, cluster assignments, and total Sum of Squared Errors (E^2)
at every iteration until assignments converge (stop changing).
    E^2 = sum_{k=1..K} sum_{x in C_k} ||x - mu_k||_2^2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class KMeansIterationLog:
    """Snapshot of K-Means state after a single iteration."""

    iteration: int
    sse: float
    centroids: np.ndarray
    labels: np.ndarray


class KMeansScratch:
    """Pure NumPy K-Means clustering with per-iteration E^2 convergence logging.

    Args:
        n_clusters: Number of clusters K.
        max_iter: Maximum number of Lloyd iterations.
        random_state: Random seed for reproducible initial centroid selection.
    """

    def __init__(
        self,
        n_clusters: int = 4,
        max_iter: int = 100,
        random_state: int = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0
        self.history_: List[KMeansIterationLog] = []

    def _init_centroids(self, X: np.ndarray) -> np.ndarray:
        """Select K well-spread initial centroids deterministically (k-means++ seeding)."""
        rng = np.random.default_rng(self.random_state)
        n_samples = X.shape[0]
        if self.n_clusters > n_samples:
            raise ValueError("n_clusters cannot exceed number of samples.")
        first_idx = int(rng.integers(0, n_samples))
        centroids = [X[first_idx].copy()]
        for _ in range(1, self.n_clusters):
            cur = np.vstack(centroids)
            sq_dists = self._pairwise_sq_distances(X, cur)
            min_sq = np.min(sq_dists, axis=1)
            total = float(np.sum(min_sq))
            if total <= 0.0:
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = min_sq / total
                next_idx = int(rng.choice(n_samples, p=probs))
            centroids.append(X[next_idx].copy())
        return np.vstack(centroids)

    @staticmethod
    def _pairwise_sq_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Compute squared Euclidean distances between every sample and every centroid."""
        diff = X[:, None, :] - centroids[None, :, :]
        return np.sum(diff ** 2, axis=2)

    @staticmethod
    def _compute_sse(X: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> float:
        """Compute total squared error E^2 = sum ||x_i - mu_{c_i}||^2."""
        assigned_centroids = centroids[labels]
        return float(np.sum((X - assigned_centroids) ** 2))

    def fit(self, X: np.ndarray) -> "KMeansScratch":
        """Run K-Means until cluster assignments stabilize or max_iter is reached."""
        X_arr = np.asarray(X, dtype=np.float64)
        centroids = self._init_centroids(X_arr)
        prev_labels: Optional[np.ndarray] = None
        self.history_ = []

        for iteration in range(1, self.max_iter + 1):
            sq_dists = self._pairwise_sq_distances(X_arr, centroids)
            labels = np.argmin(sq_dists, axis=1)

            # Recompute centroids as cluster means; re-seed any empty cluster safely
            new_centroids = centroids.copy()
            for k in range(self.n_clusters):
                members = X_arr[labels == k]
                if len(members) > 0:
                    new_centroids[k] = np.mean(members, axis=0)
                else:
                    min_dists = np.min(sq_dists, axis=1)
                    farthest_idx = int(np.argmax(min_dists))
                    new_centroids[k] = X_arr[farthest_idx].copy()

            sse = self._compute_sse(X_arr, new_centroids, labels)
            self.history_.append(
                KMeansIterationLog(
                    iteration=iteration,
                    sse=sse,
                    centroids=new_centroids.copy(),
                    labels=labels.copy(),
                )
            )

            centroids = new_centroids
            self.n_iter_ = iteration

            # Stop immediately when assignments no longer change
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels.copy()

        self.centroids_ = centroids
        self.labels_ = prev_labels if prev_labels is not None else np.zeros(len(X_arr), dtype=int)
        self.inertia_ = self.history_[-1].sse if self.history_ else 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign new samples to the nearest learned centroid by Euclidean distance."""
        if self.centroids_ is None:
            raise RuntimeError("KMeansScratch must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        sq_dists = self._pairwise_sq_distances(X_arr, self.centroids_)
        return np.argmin(sq_dists, axis=1)

    def get_sse_history(self) -> List[Dict[str, float]]:
        """Return iteration-by-iteration E^2 log suitable for JSON export and plotting."""
        return [
            {"iteration": int(entry.iteration), "sse": round(float(entry.sse), 6)}
            for entry in self.history_
        ]


def compute_elbow_curve(
    X: np.ndarray,
    k_values: Sequence[int] = (2, 3, 4, 5, 6, 7),
    random_state: int = 42,
) -> List[Dict[str, float]]:
    """Run KMeansScratch across candidate K values to build an Elbow (E^2 vs K) curve."""
    results: List[Dict[str, float]] = []
    for k in k_values:
        if k >= len(X):
            continue
        km = KMeansScratch(n_clusters=k, max_iter=100, random_state=random_state)
        km.fit(X)
        results.append({"k": int(k), "sse": round(float(km.inertia_), 6), "n_iter": int(km.n_iter_)})
    return results
