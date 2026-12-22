"""From-scratch C4.5 decision tree classifier supporting mixed numerical & categorical data.

For numerical attributes, evaluates adjacent midpoint thresholds
    t_i = (v_i + v_{i+1}) / 2
and splits into `<= t` and `> t` at the threshold maximizing Information Gain.
Categorical attributes use multi-way branching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.from_scratch.id3 import shannon_entropy


@dataclass
class C45Node:
    """Node in a mixed-type C4.5 decision tree."""

    is_leaf: bool
    prediction: int
    class_probs: Dict[int, float]
    n_samples: int
    entropy: float
    feature: Optional[str] = None
    is_numeric: bool = False
    threshold: Optional[float] = None
    info_gain: float = 0.0
    left: Optional["C45Node"] = None
    right: Optional["C45Node"] = None
    children: Dict[str, "C45Node"] = field(default_factory=dict)


class C45Classifier:
    """Pure Python/NumPy C4.5 decision tree handling continuous and categorical features.

    Args:
        max_depth: Maximum depth of the tree.
        min_samples_split: Minimum samples needed to split an internal node.
        min_samples_leaf: Minimum samples required in each child branch.
        min_gain: Minimum Information Gain required to accept a split.
        categorical_features: Explicit list of categorical column names; if None,
            inferred from pandas object/category dtypes.
    """

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 16,
        min_samples_leaf: int = 6,
        min_gain: float = 1e-4,
        categorical_features: Optional[Sequence[str]] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.categorical_features = list(categorical_features) if categorical_features else None
        self.cat_set_: set[str] = set()
        self.root_: Optional[C45Node] = None
        self.classes_: np.ndarray = np.array([0, 1], dtype=int)
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Sequence[int] | np.ndarray) -> "C45Classifier":
        """Fit C4.5 tree on mixed-type DataFrame `X` and binary/multiclass target `y`."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("C45Classifier expects a pandas DataFrame.")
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

    def _best_numeric_threshold(
        self,
        values: np.ndarray,
        y: np.ndarray,
        parent_entropy: float,
    ) -> Tuple[Optional[float], float]:
        """Find midpoint threshold t_i = (v_i + v_{i+1}) / 2 maximizing Information Gain."""
        n = len(y)
        order = np.argsort(values)
        sorted_vals = values[order]
        sorted_y = y[order]

        # Identify indices where sorted feature values strictly increase
        diff_indices = np.where(sorted_vals[:-1] != sorted_vals[1:])[0]
        if len(diff_indices) == 0:
            return None, -1.0

        # Precompute cumulative counts per class for O(N) vectorized entropy evaluation
        n_classes = len(self.classes_)
        class_to_idx = {int(c): i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[int(label)] for label in sorted_y], dtype=int)

        one_hot = np.zeros((n, n_classes), dtype=np.float64)
        one_hot[np.arange(n), y_idx] = 1.0
        cum_counts = np.cumsum(one_hot, axis=0)
        total_counts = cum_counts[-1]

        # Valid split points respecting min_samples_leaf
        valid_splits = diff_indices[
            (diff_indices + 1 >= self.min_samples_leaf)
            & (n - (diff_indices + 1) >= self.min_samples_leaf)
        ]
        if len(valid_splits) == 0:
            return None, -1.0

        left_counts = cum_counts[valid_splits]  # shape (m, C)
        right_counts = total_counts - left_counts

        left_n = (valid_splits + 1).astype(np.float64)[:, None]
        right_n = (n - (valid_splits + 1)).astype(np.float64)[:, None]

        left_p = left_counts / left_n
        right_p = right_counts / right_n

        with np.errstate(divide="ignore", invalid="ignore"):
            left_ent = -np.sum(np.where(left_p > 0, left_p * np.log2(left_p), 0.0), axis=1)
            right_ent = -np.sum(np.where(right_p > 0, right_p * np.log2(right_p), 0.0), axis=1)

        weighted_ent = (left_n[:, 0] / n) * left_ent + (right_n[:, 0] / n) * right_ent
        gains = parent_entropy - weighted_ent

        best_pos = int(np.argmax(gains))
        split_idx = int(valid_splits[best_pos])
        best_threshold = float((sorted_vals[split_idx] + sorted_vals[split_idx + 1]) / 2.0)
        return best_threshold, float(gains[best_pos])

    def _categorical_gain(self, values: np.ndarray, y: np.ndarray, parent_entropy: float) -> float:
        n = len(y)
        unique_vals = np.unique(values)
        if len(unique_vals) <= 1:
            return -1.0
        weighted_ent = 0.0
        for val in unique_vals:
            mask = values == val
            subset_y = y[mask]
            if len(subset_y) < self.min_samples_leaf:
                return -1.0
            weighted_ent += (len(subset_y) / n) * shannon_entropy(subset_y)
        return parent_entropy - weighted_ent

    def _build_tree(self, X: pd.DataFrame, y: np.ndarray, depth: int) -> C45Node:
        n_samples = len(y)
        ent = shannon_entropy(y)
        majority = self._majority_class(y)
        probs = self._class_probs(y)

        if ent == 0.0 or depth >= self.max_depth or n_samples < self.min_samples_split:
            return C45Node(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
                entropy=ent,
            )

        best_feature: Optional[str] = None
        best_is_numeric = False
        best_threshold: Optional[float] = None
        best_gain = -1.0

        for feat in self.feature_names_:
            if feat in self.cat_set_:
                vals = X[feat].astype(str).to_numpy()
                gain = self._categorical_gain(vals, y, ent)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat
                    best_is_numeric = False
                    best_threshold = None
            else:
                vals = X[feat].to_numpy(dtype=np.float64)
                threshold, gain = self._best_numeric_threshold(vals, y, ent)
                if threshold is not None and gain > best_gain:
                    best_gain = gain
                    best_feature = feat
                    best_is_numeric = True
                    best_threshold = threshold

        if best_feature is None or best_gain < self.min_gain:
            return C45Node(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
                entropy=ent,
            )

        if best_is_numeric and best_threshold is not None:
            vals = X[best_feature].to_numpy(dtype=np.float64)
            left_mask = vals <= best_threshold
            right_mask = ~left_mask
            left_node = self._build_tree(X.loc[left_mask].reset_index(drop=True), y[left_mask], depth + 1)
            right_node = self._build_tree(X.loc[right_mask].reset_index(drop=True), y[right_mask], depth + 1)
            return C45Node(
                is_leaf=False,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
                entropy=ent,
                feature=best_feature,
                is_numeric=True,
                threshold=best_threshold,
                info_gain=float(best_gain),
                left=left_node,
                right=right_node,
            )

        vals = X[best_feature].astype(str).to_numpy()
        children: Dict[str, C45Node] = {}
        for val in sorted(np.unique(vals)):
            mask = vals == val
            children[str(val)] = self._build_tree(X.loc[mask].reset_index(drop=True), y[mask], depth + 1)

        return C45Node(
            is_leaf=False,
            prediction=majority,
            class_probs=probs,
            n_samples=n_samples,
            entropy=ent,
            feature=best_feature,
            is_numeric=False,
            info_gain=float(best_gain),
            children=children,
        )

    def _predict_row_node(self, row: Dict[str, Any]) -> C45Node:
        if self.root_ is None:
            raise RuntimeError("C45Classifier must be fitted before prediction.")
        node = self.root_
        while not node.is_leaf and node.feature is not None:
            if node.is_numeric and node.threshold is not None:
                val = float(row[node.feature])
                if val <= node.threshold and node.left is not None:
                    node = node.left
                elif node.right is not None:
                    node = node.right
                else:
                    break
            else:
                val_str = str(row.get(node.feature, ""))
                if val_str in node.children:
                    node = node.children[val_str]
                else:
                    break
        return node

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels for mixed DataFrame `X`."""
        records = X.to_dict(orient="records")
        return np.array([self._predict_row_node(r).prediction for r in records], dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities for mixed DataFrame `X`."""
        records = X.to_dict(orient="records")
        proba = np.zeros((len(records), len(self.classes_)), dtype=np.float64)
        for idx, rec in enumerate(records):
            node = self._predict_row_node(rec)
            for c_idx, cls in enumerate(self.classes_):
                proba[idx, c_idx] = node.class_probs.get(int(cls), 0.0)
        return proba

    def export_rules(self, max_rules: int = 25, language: str = "tr") -> List[str]:
        """Export human-readable IF-THEN (EĞER-İSE) rules from the fitted C4.5 tree."""
        if self.root_ is None:
            return []

        rules: List[Tuple[int, str]] = []

        def _traverse(node: C45Node, conditions: List[str]) -> None:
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
                for val, child in node.children.items():
                    _traverse(child, conditions + [f"{node.feature} == '{val}'"])

        _traverse(self.root_, [])
        rules.sort(key=lambda item: item[0], reverse=True)
        return [r for _, r in rules[:max_rules]]
