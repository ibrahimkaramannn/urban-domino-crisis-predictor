"""From-scratch Single Linkage (Nearest Neighbor) agglomerative hierarchical clustering.

Computes pairwise Euclidean distances between GPS coordinates (`latitude`, `longitude`)
and iteratively merges the pair of clusters with minimum inter-cluster element distance:
    d(C_a, C_b) = min_{x in C_a, y in C_b} ||x - y||_2

Records a SciPy-compatible linkage matrix `[c1, c2, dist, size]` and exact point-pair
merge edges so cascading urban fault corridors can be traced directly on a city map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class MergeEdge:
    """Point-to-point minimum-distance link that caused a Single Linkage merge."""

    point_u: int
    point_v: int
    distance: float
    step: int


class SingleLinkageScratch:
    """Pure Python/NumPy Single Linkage hierarchical clustering algorithm.

    Args:
        n_clusters: Default number of clusters to extract upon calling `fit()`.
    """

    def __init__(self, n_clusters: int = 5) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        self.n_clusters = n_clusters
        self.linkage_matrix_: Optional[np.ndarray] = None
        self.merge_edges_: List[MergeEdge] = []
        self.labels_: Optional[np.ndarray] = None
        self.n_samples_: int = 0

    def fit(self, X: np.ndarray) -> "SingleLinkageScratch":
        """Perform full agglomerative Single Linkage clustering on 2D/ND coordinates `X`."""
        coords = np.asarray(X, dtype=np.float64)
        n = coords.shape[0]
        if n < 2:
            raise ValueError("SingleLinkageScratch requires at least 2 samples.")
        self.n_samples_ = n

        # Full pairwise Euclidean distance matrix
        diff = coords[:, None, :] - coords[None, :, :]
        point_dists = np.sqrt(np.sum(diff ** 2, axis=2))

        # Active cluster structures
        # Cluster IDs 0..n-1 are original leaves; merged clusters receive IDs n..2n-2
        active_ids: List[int] = list(range(n))
        cluster_members: Dict[int, List[int]] = {i: [i] for i in range(n)}

        # Working distance matrix among active clusters indexed by slot 0..n-1
        dist_mat = point_dists.copy()
        np.fill_diagonal(dist_mat, np.inf)

        # Track the exact leaf pair (u, v) attaining the minimum distance between slots
        nearest_u = np.broadcast_to(np.arange(n)[:, None], (n, n)).copy()
        nearest_v = np.broadcast_to(np.arange(n)[None, :], (n, n)).copy()

        active_mask = np.ones(n, dtype=bool)
        slot_cluster_id = np.arange(n, dtype=int)

        linkage_rows: List[List[float]] = []
        self.merge_edges_ = []

        for step in range(n - 1):
            # Locate the minimum distance across all active cluster pairs
            flat_min = int(np.argmin(dist_mat))
            slot_a, slot_b = divmod(flat_min, n)
            if slot_a > slot_b:
                slot_a, slot_b = slot_b, slot_a

            min_dist = float(dist_mat[slot_a, slot_b])
            cid_a = int(slot_cluster_id[slot_a])
            cid_b = int(slot_cluster_id[slot_b])
            new_cid = n + step

            # Record the exact underlying points bridging the two clusters
            u_pt = int(nearest_u[slot_a, slot_b])
            v_pt = int(nearest_v[slot_a, slot_b])
            self.merge_edges_.append(MergeEdge(point_u=u_pt, point_v=v_pt, distance=min_dist, step=step))

            merged_members = cluster_members[cid_a] + cluster_members[cid_b]
            cluster_members[new_cid] = merged_members
            linkage_rows.append([float(min(cid_a, cid_b)), float(max(cid_a, cid_b)), min_dist, float(len(merged_members))])

            # Update slot_a to represent the merged cluster and deactivate slot_b
            # Single Linkage recurrence: d(A u B, K) = min(d(A, K), d(B, K))
            better_from_b = dist_mat[slot_b, :] < dist_mat[slot_a, :]
            dist_mat[slot_a, :] = np.where(better_from_b, dist_mat[slot_b, :], dist_mat[slot_a, :])
            dist_mat[:, slot_a] = dist_mat[slot_a, :]

            nearest_u[slot_a, :] = np.where(better_from_b, nearest_u[slot_b, :], nearest_u[slot_a, :])
            nearest_v[slot_a, :] = np.where(better_from_b, nearest_v[slot_b, :], nearest_v[slot_a, :])
            # Keep symmetry for opposite direction
            nearest_u[:, slot_a] = nearest_v[slot_a, :]
            nearest_v[:, slot_a] = nearest_u[slot_a, :]

            dist_mat[slot_a, slot_a] = np.inf
            dist_mat[slot_b, :] = np.inf
            dist_mat[:, slot_b] = np.inf
            active_mask[slot_b] = False
            slot_cluster_id[slot_a] = new_cid

            # Maintain active_ids purely for clarity
            active_ids = [int(slot_cluster_id[i]) for i in range(n) if active_mask[i]]

        _ = active_ids
        self.linkage_matrix_ = np.asarray(linkage_rows, dtype=np.float64)
        self.labels_ = self.get_clusters(self.n_clusters)
        return self

    def get_clusters(self, n_clusters: int) -> np.ndarray:
        """Cut the Single Linkage dendrogram to obtain exactly `n_clusters` cluster labels."""
        if self.linkage_matrix_ is None:
            raise RuntimeError("SingleLinkageScratch must be fitted before get_clusters().")
        n = self.n_samples_
        k = max(1, min(int(n_clusters), n))
        n_merges = n - k

        # Replay first `n_merges` merges via Union-Find
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for edge in self.merge_edges_[:n_merges]:
            ra, rb = find(edge.point_u), find(edge.point_v)
            if ra != rb:
                parent[rb] = ra

        roots = [find(i) for i in range(n)]
        # Re-index cluster IDs by descending cluster size (0 = largest corridor)
        unique_roots, counts = np.unique(roots, return_counts=True)
        order = np.argsort(-counts)
        root_to_label = {int(unique_roots[idx]): int(new_lbl) for new_lbl, idx in enumerate(order)}
        return np.array([root_to_label[r] for r in roots], dtype=int)

    def get_corridor_edges(self, n_clusters: int) -> List[Tuple[int, int, int, float]]:
        """Return active chain edges `(u, v, cluster_label, dist)` inside the cut clusters."""
        labels = self.get_clusters(n_clusters)
        n_merges = self.n_samples_ - max(1, min(int(n_clusters), self.n_samples_))
        edges: List[Tuple[int, int, int, float]] = []
        for edge in self.merge_edges_[:n_merges]:
            lbl_u = int(labels[edge.point_u])
            lbl_v = int(labels[edge.point_v])
            if lbl_u == lbl_v:
                edges.append((edge.point_u, edge.point_v, lbl_u, edge.distance))
        return edges
