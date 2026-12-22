"""Unit tests verifying mathematical correctness of all from-scratch algorithms and pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.generate_data import generate_crisis_baskets, generate_urban_faults
from src.from_scratch.c45 import C45Classifier
from src.from_scratch.gini_cart import GiniCARTClassifier, gini_impurity
from src.from_scratch.id3 import ID3Classifier, shannon_entropy
from src.from_scratch.kmeans import KMeansScratch
from src.from_scratch.knn import KNNClassifier
from src.from_scratch.single_linkage import SingleLinkageScratch
from src.from_scratch.twoing import TwoingClassifier, twoing_score
from src.models.apriori_engine import mine_domino_rules
from src.preprocessing.pipeline import MinMaxScalerScratch, UrbanDataPreprocessor


def test_entropy_and_gini_formulas() -> None:
    """Verify Shannon entropy and Gini impurity against analytical values."""
    balanced = np.array([0, 0, 1, 1])
    pure = np.array([1, 1, 1, 1])
    assert pytest.approx(shannon_entropy(balanced), abs=1e-9) == 1.0
    assert pytest.approx(shannon_entropy(pure), abs=1e-9) == 0.0
    assert pytest.approx(gini_impurity(balanced), abs=1e-9) == 0.5
    assert pytest.approx(gini_impurity(pure), abs=1e-9) == 0.0


def test_twoing_formula_exact() -> None:
    """Verify Twoing Phi(B | d) formula on a pure split and an identical split."""
    # Pure 50/50 split: 2 * 0.5 * 0.5 * (|1 - 0| + |0 - 1|) = 1.0
    y_left = np.array([0, 0, 0])
    y_right = np.array([1, 1, 1])
    classes = np.array([0, 1])
    assert pytest.approx(twoing_score(y_left, y_right, classes), abs=1e-9) == 1.0

    # Identical distributions: Phi = 0.0
    y_same = np.array([0, 1])
    assert pytest.approx(twoing_score(y_same, y_same, classes), abs=1e-9) == 0.0


def test_minmax_scaler_and_preprocessing_pipeline() -> None:
    """Verify Min-Max normalization bounds [0, 1] and missing/outlier cleaning."""
    scaler = MinMaxScalerScratch()
    X = np.array([[10.0, 5.0], [20.0, 5.0], [30.0, 5.0]])
    X_norm = scaler.fit_transform(X)
    assert np.allclose(X_norm[:, 0], [0.0, 0.5, 1.0])
    assert np.allclose(X_norm[:, 1], [0.0, 0.0, 0.0])

    raw = generate_urban_faults(n_rows=300, seed=42)
    prep = UrbanDataPreprocessor()
    cleaned, report = prep.fit_clean(raw)
    assert len(report.missing_before) > 0
    assert len(report.missing_after) == 0
    assert cleaned["infrastructure_age"].between(1.0, 80.0).all()
    assert cleaned["team_load_pct"].between(0.0, 100.0).all()

    discretized = prep.discretize_for_id3(cleaned)
    assert "infrastructure_age_bin" in discretized.columns
    assert "team_load_bin" in discretized.columns


def test_id3_fit_predict_and_rules() -> None:
    """ID3 should perfectly separate a deterministic categorical rule and export rules."""
    df = pd.DataFrame(
        {
            "weather": ["Fırtına", "Fırtına", "Fırtına", "Fırtına", "Açık", "Açık", "Açık", "Açık"],
            "load": ["Yüksek", "Yüksek", "Düşük", "Düşük", "Yüksek", "Yüksek", "Düşük", "Düşük"],
        }
    )
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    clf = ID3Classifier(max_depth=3, min_samples_split=2, min_gain=1e-6).fit(df, y)
    preds = clf.predict(df)
    assert np.array_equal(preds, y)
    rules = clf.export_rules(language="tr")
    assert len(rules) >= 2
    assert any("EĞER" in r and "İSE" in r for r in rules)


def test_c45_twoing_gini_mixed_classification() -> None:
    """C4.5, Twoing, and Gini/CART should learn mixed numeric + categorical boundaries."""
    rng = np.random.default_rng(7)
    n = 120
    load = rng.uniform(20.0, 100.0, size=n)
    weather = rng.choice(["Açık", "Fırtına"], size=n)
    y = ((load > 65.0) | ((weather == "Fırtına") & (load > 45.0))).astype(int)
    X = pd.DataFrame({"team_load_pct": load, "weather": weather})

    for clf in (
        C45Classifier(max_depth=4, min_samples_split=6, min_samples_leaf=2, categorical_features=["weather"]),
        TwoingClassifier(max_depth=4, min_samples_split=6, min_samples_leaf=2, categorical_features=["weather"]),
        GiniCARTClassifier(max_depth=4, min_samples_split=6, min_samples_leaf=2, categorical_features=["weather"]),
    ):
        clf.fit(X, y)
        acc = float(np.mean(clf.predict(X) == y))
        proba = clf.predict_proba(X)
        assert acc >= 0.92
        assert proba.shape == (n, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert len(clf.export_rules(language="tr")) >= 2


def test_knn_uniform_and_weighted_modes() -> None:
    """Verify KNN supports both majority voting and 1/d^2 weighted voting."""
    X_train = np.array([[0.0, 0.0], [0.05, 0.0], [0.8, 0.8], [0.85, 0.85], [0.9, 0.9]])
    y_train = np.array([1, 1, 0, 0, 0])
    X_query = np.array([[0.01, 0.0]])

    # With k=5, unweighted majority votes class 0 (3 vs 2), while 1/d^2 votes class 1!
    knn_unweighted = KNNClassifier(n_neighbors=5, weighted=False).fit(X_train, y_train)
    knn_weighted = KNNClassifier(n_neighbors=5, weighted=True).fit(X_train, y_train)

    assert int(knn_unweighted.predict(X_query)[0]) == 0
    assert int(knn_weighted.predict(X_query)[0]) == 1


def test_kmeans_convergence_and_sse_tracking() -> None:
    """Verify K-Means separates distinct blobs and monotonically tracks E^2 history."""
    cluster_a = np.array([[0.0, 0.0], [0.1, 0.1], [0.0, 0.2], [0.15, 0.05]])
    cluster_b = np.array([[10.0, 10.0], [10.1, 9.9], [9.9, 10.2], [10.2, 10.0]])
    X = np.vstack([cluster_a, cluster_b])

    km = KMeansScratch(n_clusters=2, max_iter=50, random_state=42).fit(X)
    assert km.labels_ is not None
    assert len(set(km.labels_[:4])) == 1
    assert len(set(km.labels_[4:])) == 1
    assert km.labels_[0] != km.labels_[4]
    assert len(km.history_) >= 1
    assert km.history_[-1].sse <= km.history_[0].sse + 1e-9


def test_single_linkage_chaining_corridors() -> None:
    """Verify Single Linkage connects two separated linear corridors accurately."""
    # Corridor 1 along y=0, Corridor 2 along y=5
    c1 = np.column_stack([np.linspace(0.0, 1.0, 8), np.zeros(8)])
    c2 = np.column_stack([np.linspace(0.0, 1.0, 8), np.full(8, 5.0)])
    X = np.vstack([c1, c2])

    sl = SingleLinkageScratch(n_clusters=2).fit(X)
    assert sl.linkage_matrix_ is not None
    assert sl.linkage_matrix_.shape == (len(X) - 1, 4)
    labels = sl.get_clusters(2)
    assert len(set(labels[:8])) == 1
    assert len(set(labels[8:])) == 1
    assert labels[0] != labels[8]
    edges = sl.get_corridor_edges(2)
    assert len(edges) == len(X) - 2


def test_apriori_discovers_domino_rules() -> None:
    """Verify Apriori engine extracts strong cascading rules from generated crisis baskets."""
    baskets = generate_crisis_baskets(n_baskets=300, seed=42)
    itemsets, rules = mine_domino_rules(baskets, min_support=0.05, min_confidence=0.50, min_lift=1.2)
    assert not itemsets.empty
    assert not rules.empty
    assert (rules["lift"] >= 1.2).all()
