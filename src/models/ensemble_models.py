"""Library-backed ensemble classifiers: Random Forest and XGBoost.

Provides clean wrappers with deterministic seeds, probability predictions, and
sorted feature importance extraction for dashboard visualization.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def build_random_forest(random_state: int = 42) -> RandomForestClassifier:
    """Create a tuned RandomForestClassifier for urban SLA breach prediction."""
    return RandomForestClassifier(
        n_estimators=220,
        max_depth=12,
        min_samples_split=8,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )


def build_xgboost(random_state: int = 42) -> XGBClassifier:
    """Create a tuned XGBClassifier for urban SLA breach prediction."""
    return XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.2,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=4,
    )


def extract_feature_importance(
    model: RandomForestClassifier | XGBClassifier,
    feature_names: Sequence[str],
    top_n: int = 15,
) -> List[Dict[str, float | str]]:
    """Extract top-N feature importances as JSON-serializable records."""
    importances = np.asarray(model.feature_importances_, dtype=float)
    df = pd.DataFrame({"feature": list(feature_names), "importance": importances})
    df = df.sort_values("importance", ascending=False).head(top_n)
    return [
        {"feature": str(row["feature"]), "importance": round(float(row["importance"]), 5)}
        for _, row in df.iterrows()
    ]
