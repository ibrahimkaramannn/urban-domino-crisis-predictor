"""From-scratch Twoing binary decision tree classifier.

Performs mandatory binary splits (left/right) at every internal node by maximizing
the Twoing goodness-of-split criterion:
    Phi(B | d) = 2 * (|B_left| / |T|) * (|B_right| / |T|)
                 * sum_j |P(C_j | B_left) - P(C_j | B_right)|
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


def twoing_score(y_left: np.ndarray, y_right: np.ndarray, classes: np.ndarray) -> float:
    """Compute the exact Twoing splitting criterion Phi(B | d)."""
    n_left = len(y_left)
    n_right = len(y_right)
    n_total = n_left + n_right
    if n_left == 0 or n_right == 0 or n_total == 0:
        return 0.0

    p_left = n_left / n_total
    p_right = n_right / n_total
    diff_sum = 0.0
    for cls in classes:
        prob_c_left = float(np.sum(y_left == cls)) / n_left
        prob_c_right = float(np.sum(y_right == cls)) / n_right
        diff_sum += abs(prob_c_left - prob_c_right)

    return float(2.0 * p_left * p_right * diff_sum)


@dataclass
class TwoingNode:
    """Binary decision node using the Twoing criterion."""

    is_leaf: bool
    prediction: int
    class_probs: Dict[int, float]
    n_samples: int
    feature: Optional[str] = None
    is_numeric: bool = False
    threshold: Optional[float] = None
    left_categories: Optional[Set[str]] = None
    phi_score: float = 0.0
    left: Optional["TwoingNode"] = None
    right: Optional["TwoingNode"] = None


class TwoingClassifier:
    """Pure Python/NumPy binary decision tree using the Twoing splitting rule.

    Args:
        max_depth: Maximum depth of the binary tree.
        min_samples_split: Minimum node size required to attempt a split.
        min_samples_leaf: Minimum samples required in each side of a binary split.
        min_phi: Minimum Twoing goodness score Phi(B | d) required to split.
        categorical_features: Optional list of categorical column names.
    """

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 16,
        min_samples_leaf: int = 6,
        min_phi: float = 1e-4,
        categorical_features: Optional[Sequence[str]] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_phi = min_phi
        self.categorical_features = list(categorical_features) if categorical_features else None
        self.cat_set_: Set[str] = set()
        self.root_: Optional[TwoingNode] = None
        self.classes_: np.ndarray = np.array([0, 1], dtype=int)
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Sequence[int] | np.ndarray) -> "TwoingClassifier":
        """Fit binary Twoing tree on mixed-type DataFrame `X`."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TwoingClassifier expects a pandas DataFrame.")
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        self.feature_names_ = list(X.columns)

        if self.categorical_features is not None:
            self.cat_set_ = set(self.categorical_features)
        else:
            self.cat_set_ = {
                c
                for c in X.columns
                if pd.api.types.is_object_dtype(X[c])
                or pd.api.types.is_string_dtype(X[c])
                or isinstance(X[c].dtype, pd.CategoricalDtype)
            }

        self.root_ = self._build_tree(X.reset_index(drop=True), y_arr, depth=0)
        return self

    def _class_probs(self, y: np.ndarray) -> Dict[int, float]:
        n = len(y)
        return {int(c): float(np.sum(y == c) / n) if n > 0 else 0.0 for c in self.classes_}

    def _majority_class(self, y: np.ndarray) -> int:
        vals, counts = np.unique(y, return_counts=True)
        return int(vals[np.argmax(counts)])

    def _best_numeric_split(self, values: np.ndarray, y: np.ndarray) -> Tuple[Optional[float], float]:
        """Vectorized evaluation of Twoing Phi over all adjacent midpoint thresholds."""
        n = len(y)
        order = np.argsort(values)
        sorted_vals = values[order]
        sorted_y = y[order]

        diff_indices = np.where(sorted_vals[:-1] != sorted_vals[1:])[0]
        valid_splits = diff_indices[
            (diff_indices + 1 >= self.min_samples_leaf)
            & (n - (diff_indices + 1) >= self.min_samples_leaf)
        ]
        if len(valid_splits) == 0:
            return None, -1.0

        n_classes = len(self.classes_)
        class_to_idx = {int(c): i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[int(lbl)] for lbl in sorted_y], dtype=int)
        one_hot = np.zeros((n, n_classes), dtype=np.float64)
        one_hot[np.arange(n), y_idx] = 1.0
        cum_counts = np.cumsum(one_hot, axis=0)
        total_counts = cum_counts[-1]

        left_counts = cum_counts[valid_splits]
        right_counts = total_counts - left_counts
        left_n = (valid_splits + 1).astype(np.float64)[:, None]
        right_n = (n - (valid_splits + 1)).astype(np.float64)[:, None]

        p_c_left = left_counts / left_n
        p_c_right = right_counts / right_n
        diff_sum = np.sum(np.abs(p_c_left - p_c_right), axis=1)

        p_left = left_n[:, 0] / n
        p_right = right_n[:, 0] / n
        phis = 2.0 * p_left * p_right * diff_sum

        best_pos = int(np.argmax(phis))
        split_idx = int(valid_splits[best_pos])
        best_threshold = float((sorted_vals[split_idx] + sorted_vals[split_idx + 1]) / 2.0)
        return best_threshold, float(phis[best_pos])

    def _best_categorical_split(
        self,
        values: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[Optional[Set[str]], float]:
        """Find optimal binary subset partition (left_set vs right_set) maximizing Phi.

        For low-cardinality attributes (<= 10 unique values), enumerates all unique
        non-empty bipartitions. For higher-cardinality attributes in binary classification,
        sorts categories by positive-class probability (Breiman's theorem guarantees
        exact optimality among all 2^(k-1)-1 bipartitions).
        """
        unique_vals = sorted(np.unique(values).tolist())
        k = len(unique_vals)
        if k <= 1:
            return None, -1.0

        n = len(y)
        best_subset: Optional[Set[str]] = None
        best_phi = -1.0

        if k <= 10:
            # Enumerate all unique bipartitions (up to floor(k/2) to avoid mirror duplicates)
            for r in range(1, k // 2 + 1):
                for comb in combinations(unique_vals, r):
                    if k % 2 == 0 and r == k // 2 and comb[0] != unique_vals[0]:
                        continue
                    subset = set(comb)
                    left_mask = np.isin(values, list(subset))
                    n_left = int(np.sum(left_mask))
                    n_right = n - n_left
                    if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                        continue
                    phi = twoing_score(y[left_mask], y[~left_mask], self.classes_)
                    if phi > best_phi:
                        best_phi = phi
                        best_subset = subset
        else:
            # Order categories by P(y == positive_class | category)
            pos_cls = int(self.classes_[-1])
            cat_rates = [
                (float(np.mean(y[values == v] == pos_cls)), v)
                for v in unique_vals
            ]
            cat_rates.sort(key=lambda pair: pair[0])
            ordered_vals = [v for _, v in cat_rates]
            for split_i in range(1, k):
                subset = set(ordered_vals[:split_i])
                left_mask = np.isin(values, list(subset))
                n_left = int(np.sum(left_mask))
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                phi = twoing_score(y[left_mask], y[~left_mask], self.classes_)
                if phi > best_phi:
                    best_phi = phi
                    best_subset = subset

        return best_subset, best_phi

    def _build_tree(self, X: pd.DataFrame, y: np.ndarray, depth: int) -> TwoingNode:
        n_samples = len(y)
        majority = self._majority_class(y)
        probs = self._class_probs(y)

        if len(np.unique(y)) <= 1 or depth >= self.max_depth or n_samples < self.min_samples_split:
            return TwoingNode(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
            )

        best_feature: Optional[str] = None
        best_is_numeric = False
        best_threshold: Optional[float] = None
        best_left_cats: Optional[Set[str]] = None
        best_phi = -1.0

        for feat in self.feature_names_:
            if feat in self.cat_set_:
                vals = X[feat].astype(str).to_numpy()
                left_cats, phi = self._best_categorical_split(vals, y)
                if left_cats is not None and phi > best_phi:
                    best_phi = phi
                    best_feature = feat
                    best_is_numeric = False
                    best_threshold = None
                    best_left_cats = left_cats
            else:
                vals = X[feat].to_numpy(dtype=np.float64)
                threshold, phi = self._best_numeric_split(vals, y)
                if threshold is not None and phi > best_phi:
                    best_phi = phi
                    best_feature = feat
                    best_is_numeric = True
                    best_threshold = threshold
                    best_left_cats = None

        if best_feature is None or best_phi < self.min_phi:
            return TwoingNode(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
            )

        if best_is_numeric and best_threshold is not None:
            left_mask = X[best_feature].to_numpy(dtype=np.float64) <= best_threshold
        else:
            assert best_left_cats is not None
            left_mask = np.isin(X[best_feature].astype(str).to_numpy(), list(best_left_cats))

        right_mask = ~left_mask
        left_node = self._build_tree(X.loc[left_mask].reset_index(drop=True), y[left_mask], depth + 1)
        right_node = self._build_tree(X.loc[right_mask].reset_index(drop=True), y[right_mask], depth + 1)

        return TwoingNode(
            is_leaf=False,
            prediction=majority,
            class_probs=probs,
            n_samples=n_samples,
            feature=best_feature,
            is_numeric=best_is_numeric,
            threshold=best_threshold,
            left_categories=best_left_cats,
            phi_score=float(best_phi),
            left=left_node,
            right=right_node,
        )

    def _predict_row_node(self, row: Dict[str, Any]) -> TwoingNode:
        if self.root_ is None:
            raise RuntimeError("TwoingClassifier must be fitted before prediction.")
        node = self.root_
        while not node.is_leaf and node.feature is not None:
            if node.is_numeric and node.threshold is not None:
                go_left = float(row[node.feature]) <= node.threshold
            else:
                go_left = str(row.get(node.feature, "")) in (node.left_categories or set())
            next_node = node.left if go_left else node.right
            if next_node is None:
                break
            node = next_node
        return node

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels for mixed DataFrame `X`."""
        records = X.to_dict(orient="records")
        return np.array([self._predict_row_node(r).prediction for r in records], dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities from leaf class proportions."""
        records = X.to_dict(orient="records")
        proba = np.zeros((len(records), len(self.classes_)), dtype=np.float64)
        for idx, rec in enumerate(records):
            node = self._predict_row_node(rec)
            for c_idx, cls in enumerate(self.classes_):
                proba[idx, c_idx] = node.class_probs.get(int(cls), 0.0)
        return proba

    def export_rules(self, max_rules: int = 25, language: str = "tr") -> List[str]:
        """Export human-readable IF-THEN (EĞER-İSE) binary decision rules."""
        if self.root_ is None:
            return []

        rules: List[Tuple[int, str]] = []

        def _traverse(node: TwoingNode, conditions: List[str]) -> None:
            if node.is_leaf:
                if language == "tr":
                    outcome = "SLA İhlali / Kriz (1)" if node.prediction == 1 else "Zamanında Çözüm (0)"
                    prob_pos = node.class_probs.get(1, 0.0) * 100.0
                    cond_str = " VE ".join(conditions) if conditions else "Tüm Kayıtlar"
                    rule = (
                        f"EĞER {cond_str} İSE -> {outcome} "
                        f"[Kriz Olasılığı: %{prob_pos:.1f}, Örnek: {node.n_samples}]"
                    )
                else:
                    cond_str = " AND ".join(conditions) if conditions else "ALL"
                    rule = f"IF {cond_str} THEN class={node.prediction} (n={node.n_samples})"
                rules.append((node.n_samples, rule))
                return

            if node.is_numeric and node.threshold is not None:
                if node.left is not None:
                    _traverse(node.left, conditions + [f"{node.feature} <= {node.threshold:.2f}"])
                if node.right is not None:
                    _traverse(node.right, conditions + [f"{node.feature} > {node.threshold:.2f}"])
            else:
                cats = sorted(node.left_categories or set())
                cat_label = "{" + ", ".join(cats[:4]) + (", ..." if len(cats) > 4 else "") + "}"
                if node.left is not None:
                    _traverse(node.left, conditions + [f"{node.feature} ∈ {cat_label}"])
                if node.right is not None:
                    _traverse(node.right, conditions + [f"{node.feature} ∉ {cat_label}"])

        _traverse(self.root_, [])
        rules.sort(key=lambda item: item[0], reverse=True)
        return [r for _, r in rules[:max_rules]]
