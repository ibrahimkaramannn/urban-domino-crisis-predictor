"""From-scratch Gini / CART (Classification and Regression Trees) classifier.

Performs mandatory binary splits at every node by minimizing the weighted Gini
impurity:
    Gini(T) = 1 - sum(p_i^2)
    Gini_split(T, B) = (|B_left| / |T|) * Gini(B_left)
                     + (|B_right| / |T|) * Gini(B_right)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


def gini_impurity(y: np.ndarray) -> float:
    """Compute Gini impurity Gini(T) = 1 - sum(p_i^2)."""
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    return float(1.0 - np.sum(probs ** 2))


@dataclass
class GiniNode:
    """Binary decision node using Gini impurity (CART)."""

    is_leaf: bool
    prediction: int
    class_probs: Dict[int, float]
    n_samples: int
    gini: float
    feature: Optional[str] = None
    is_numeric: bool = False
    threshold: Optional[float] = None
    left_categories: Optional[Set[str]] = None
    weighted_gini: float = 0.0
    left: Optional["GiniNode"] = None
    right: Optional["GiniNode"] = None


class GiniCARTClassifier:
    """Pure Python/NumPy CART binary decision tree using Gini impurity.

    Args:
        max_depth: Maximum depth of the binary tree.
        min_samples_split: Minimum samples needed to split a node.
        min_samples_leaf: Minimum samples required in each child leaf.
        min_impurity_decrease: Minimum reduction in Gini required to split.
        categorical_features: Optional list of categorical column names.
    """

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 16,
        min_samples_leaf: int = 6,
        min_impurity_decrease: float = 1e-4,
        categorical_features: Optional[Sequence[str]] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.categorical_features = list(categorical_features) if categorical_features else None
        self.cat_set_: Set[str] = set()
        self.root_: Optional[GiniNode] = None
        self.classes_: np.ndarray = np.array([0, 1], dtype=int)
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Sequence[int] | np.ndarray) -> "GiniCARTClassifier":
        """Fit CART decision tree on mixed-type DataFrame `X`."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("GiniCARTClassifier expects a pandas DataFrame.")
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
        """Vectorized search for midpoint threshold minimizing weighted Gini impurity."""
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
            return None, float("inf")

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

        left_gini = 1.0 - np.sum((left_counts / left_n) ** 2, axis=1)
        right_gini = 1.0 - np.sum((right_counts / right_n) ** 2, axis=1)
        weighted_ginis = (left_n[:, 0] / n) * left_gini + (right_n[:, 0] / n) * right_gini

        best_pos = int(np.argmin(weighted_ginis))
        split_idx = int(valid_splits[best_pos])
        best_threshold = float((sorted_vals[split_idx] + sorted_vals[split_idx + 1]) / 2.0)
        return best_threshold, float(weighted_ginis[best_pos])

    def _best_categorical_split(
        self,
        values: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[Optional[Set[str]], float]:
        """Find binary subset partition minimizing weighted Gini impurity."""
        unique_vals = sorted(np.unique(values).tolist())
        k = len(unique_vals)
        if k <= 1:
            return None, float("inf")

        n = len(y)
        best_subset: Optional[Set[str]] = None
        best_w_gini = float("inf")

        if k <= 10:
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
                    w_gini = (n_left / n) * gini_impurity(y[left_mask]) + (n_right / n) * gini_impurity(y[~left_mask])
                    if w_gini < best_w_gini:
                        best_w_gini = w_gini
                        best_subset = subset
        else:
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
                w_gini = (n_left / n) * gini_impurity(y[left_mask]) + (n_right / n) * gini_impurity(y[~left_mask])
                if w_gini < best_w_gini:
                    best_w_gini = w_gini
                    best_subset = subset

        return best_subset, best_w_gini

    def _build_tree(self, X: pd.DataFrame, y: np.ndarray, depth: int) -> GiniNode:
        n_samples = len(y)
        parent_gini = gini_impurity(y)
        majority = self._majority_class(y)
        probs = self._class_probs(y)

        if parent_gini == 0.0 or depth >= self.max_depth or n_samples < self.min_samples_split:
            return GiniNode(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
                gini=parent_gini,
            )

        best_feature: Optional[str] = None
        best_is_numeric = False
        best_threshold: Optional[float] = None
        best_left_cats: Optional[Set[str]] = None
        best_w_gini = float("inf")

        for feat in self.feature_names_:
            if feat in self.cat_set_:
                vals = X[feat].astype(str).to_numpy()
                left_cats, w_gini = self._best_categorical_split(vals, y)
                if left_cats is not None and w_gini < best_w_gini:
                    best_w_gini = w_gini
                    best_feature = feat
                    best_is_numeric = False
                    best_threshold = None
                    best_left_cats = left_cats
            else:
                vals = X[feat].to_numpy(dtype=np.float64)
                threshold, w_gini = self._best_numeric_split(vals, y)
                if threshold is not None and w_gini < best_w_gini:
                    best_w_gini = w_gini
                    best_feature = feat
                    best_is_numeric = True
                    best_threshold = threshold
                    best_left_cats = None

        if best_feature is None or (parent_gini - best_w_gini) < self.min_impurity_decrease:
            return GiniNode(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
                gini=parent_gini,
            )

        if best_is_numeric and best_threshold is not None:
            left_mask = X[best_feature].to_numpy(dtype=np.float64) <= best_threshold
        else:
            assert best_left_cats is not None
            left_mask = np.isin(X[best_feature].astype(str).to_numpy(), list(best_left_cats))

        right_mask = ~left_mask
        left_node = self._build_tree(X.loc[left_mask].reset_index(drop=True), y[left_mask], depth + 1)
        right_node = self._build_tree(X.loc[right_mask].reset_index(drop=True), y[right_mask], depth + 1)

        return GiniNode(
            is_leaf=False,
            prediction=majority,
            class_probs=probs,
            n_samples=n_samples,
            gini=parent_gini,
            feature=best_feature,
            is_numeric=best_is_numeric,
            threshold=best_threshold,
            left_categories=best_left_cats,
            weighted_gini=float(best_w_gini),
            left=left_node,
            right=right_node,
        )

    def _predict_row_node(self, row: Dict[str, Any]) -> GiniNode:
        if self.root_ is None:
            raise RuntimeError("GiniCARTClassifier must be fitted before prediction.")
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
        """Export human-readable IF-THEN (EĞER-İSE) rules from the fitted CART tree."""
        if self.root_ is None:
            return []

        rules: List[Tuple[int, str]] = []

        def _traverse(node: GiniNode, conditions: List[str]) -> None:
            if node.is_leaf:
                if language == "tr":
                    outcome = "SLA İhlali / Kriz (1)" if node.prediction == 1 else "Zamanında Çözüm (0)"
                    prob_pos = node.class_probs.get(1, 0.0) * 100.0
                    cond_str = " VE ".join(conditions) if conditions else "Tüm Kayıtlar"
                    rule = (
                        f"EĞER {cond_str} İSE -> {outcome} "
                        f"[Kriz Olasılığı: %{prob_pos:.1f}, Gini: {node.gini:.3f}, Örnek: {node.n_samples}]"
                    )
                else:
                    cond_str = " AND ".join(conditions) if conditions else "ALL"
                    rule = f"IF {cond_str} THEN class={node.prediction} (gini={node.gini:.3f}, n={node.n_samples})"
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
