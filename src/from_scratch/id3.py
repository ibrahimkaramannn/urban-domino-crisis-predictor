"""From-scratch ID3 (Iterative Dichotomiser 3) decision tree classifier.

Operates exclusively on discrete/categorical features using Shannon Entropy
and Information Gain:
    H(T) = -sum(p_i * log2(p_i))
    IG(T, A) = H(T) - sum((|T_v| / |T|) * H(T_v))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def shannon_entropy(y: np.ndarray) -> float:
    """Compute Shannon entropy H(T) = -sum(p_i * log2(p_i)) in bits."""
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log2(probs)))


@dataclass
class ID3Node:
    """Node in an ID3 multi-way categorical decision tree."""

    is_leaf: bool
    prediction: int
    class_probs: Dict[int, float]
    n_samples: int
    entropy: float
    feature: Optional[str] = None
    info_gain: float = 0.0
    children: Dict[str, "ID3Node"] = field(default_factory=dict)


class ID3Classifier:
    """Pure Python/NumPy ID3 decision tree for categorical/discretized features.

    Args:
        max_depth: Maximum depth of the tree.
        min_samples_split: Minimum samples required to attempt a split.
        min_gain: Minimum Information Gain required to create a split.
    """

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 12,
        min_gain: float = 1e-4,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.root_: Optional[ID3Node] = None
        self.classes_: np.ndarray = np.array([0, 1], dtype=int)
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Sequence[int] | np.ndarray) -> "ID3Classifier":
        """Build the ID3 decision tree from discretized categorical DataFrame `X`."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ID3Classifier expects a pandas DataFrame of categorical columns.")
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        self.feature_names_ = list(X.columns)
        X_str = X.astype(str).reset_index(drop=True)
        self.root_ = self._build_tree(X_str, y_arr, remaining_features=list(X_str.columns), depth=0)
        return self

    def _class_probs(self, y: np.ndarray) -> Dict[int, float]:
        n = len(y)
        return {int(c): float(np.sum(y == c) / n) if n > 0 else 0.0 for c in self.classes_}

    def _majority_class(self, y: np.ndarray) -> int:
        vals, counts = np.unique(y, return_counts=True)
        return int(vals[np.argmax(counts)])

    def _information_gain(self, col_values: np.ndarray, y: np.ndarray, parent_entropy: float) -> float:
        n = len(y)
        unique_vals = np.unique(col_values)
        weighted_entropy = 0.0
        for val in unique_vals:
            mask = col_values == val
            subset_y = y[mask]
            weighted_entropy += (len(subset_y) / n) * shannon_entropy(subset_y)
        return parent_entropy - weighted_entropy

    def _build_tree(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        remaining_features: List[str],
        depth: int,
    ) -> ID3Node:
        n_samples = len(y)
        ent = shannon_entropy(y)
        majority = self._majority_class(y)
        probs = self._class_probs(y)

        # Stopping conditions: pure node, depth limit, too few samples, or no features left
        if (
            ent == 0.0
            or depth >= self.max_depth
            or n_samples < self.min_samples_split
            or len(remaining_features) == 0
        ):
            return ID3Node(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
                entropy=ent,
            )

        best_feature: Optional[str] = None
        best_gain = -1.0

        for feat in remaining_features:
            col_vals = X[feat].to_numpy()
            if len(np.unique(col_vals)) <= 1:
                continue
            gain = self._information_gain(col_vals, y, ent)
            if gain > best_gain:
                best_gain = gain
                best_feature = feat

        if best_feature is None or best_gain < self.min_gain:
            return ID3Node(
                is_leaf=True,
                prediction=majority,
                class_probs=probs,
                n_samples=n_samples,
                entropy=ent,
            )

        next_features = [f for f in remaining_features if f != best_feature]
        children: Dict[str, ID3Node] = {}
        col_vals = X[best_feature].to_numpy()

        for val in sorted(np.unique(col_vals)):
            mask = col_vals == val
            child_X = X.loc[mask].reset_index(drop=True)
            child_y = y[mask]
            children[str(val)] = self._build_tree(child_X, child_y, next_features, depth + 1)

        return ID3Node(
            is_leaf=False,
            prediction=majority,
            class_probs=probs,
            n_samples=n_samples,
            entropy=ent,
            feature=best_feature,
            info_gain=float(best_gain),
            children=children,
        )

    def _predict_row_node(self, row: Dict[str, Any]) -> ID3Node:
        if self.root_ is None:
            raise RuntimeError("ID3Classifier must be fitted before prediction.")
        node = self.root_
        while not node.is_leaf and node.feature is not None:
            val = str(row.get(node.feature, ""))
            if val in node.children:
                node = node.children[val]
            else:
                # Fallback to current internal node's class distribution for unseen categories
                break
        return node

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels for rows in categorical DataFrame `X`."""
        records = X.astype(str).to_dict(orient="records")
        return np.array([self._predict_row_node(r).prediction for r in records], dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities based on leaf class frequencies."""
        records = X.astype(str).to_dict(orient="records")
        proba = np.zeros((len(records), len(self.classes_)), dtype=np.float64)
        for idx, rec in enumerate(records):
            node = self._predict_row_node(rec)
            for c_idx, cls in enumerate(self.classes_):
                proba[idx, c_idx] = node.class_probs.get(int(cls), 0.0)
        return proba

    def export_rules(self, max_rules: int = 25, language: str = "tr") -> List[str]:
        """Export learned tree paths as human-readable IF-THEN (EĞER-İSE) rules."""
        if self.root_ is None:
            return []

        rules: List[tuple[int, str]] = []

        def _traverse(node: ID3Node, conditions: List[str]) -> None:
            if node.is_leaf or not node.children:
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

            for val, child in node.children.items():
                _traverse(child, conditions + [f"{node.feature} == '{val}'"])

        _traverse(self.root_, [])
        # Show the highest-support rules first for readability
        rules.sort(key=lambda item: item[0], reverse=True)
        return [r for _, r in rules[:max_rules]]
