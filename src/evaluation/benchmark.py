"""Unified training, evaluation, and artifact generation pipeline for all 10 algorithms.

Evaluates all 7 supervised classifiers on an identical stratified 80/20 split,
runs K-Means district profiling, Single Linkage GPS corridor clustering, and
Apriori domino-effect association mining, then persists:
  - `results/benchmark_metrics.json`
  - `results/model_artifacts.pkl`
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.from_scratch.c45 import C45Classifier
from src.from_scratch.gini_cart import GiniCARTClassifier
from src.from_scratch.id3 import ID3Classifier
from src.from_scratch.kmeans import KMeansScratch, compute_elbow_curve
from src.from_scratch.knn import KNNClassifier
from src.from_scratch.single_linkage import SingleLinkageScratch
from src.from_scratch.twoing import TwoingClassifier
from src.models.apriori_engine import mine_domino_rules
from src.models.ensemble_models import (
    build_random_forest,
    build_xgboost,
    extract_feature_importance,
)
from src.preprocessing.pipeline import (
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    UrbanDataPreprocessor,
    build_district_profile_table,
)


def _evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    train_time_sec: float,
) -> Dict[str, Any]:
    """Compute standard classification benchmark metrics and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    roc_auc = float(roc_auc_score(y_true, y_prob)) if y_prob is not None else None
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "train_time_sec": round(float(train_time_sec), 4),
        "confusion_matrix": cm.tolist(),
    }


def _select_high_risk_corridor_sample(
    cleaned_df: pd.DataFrame,
    sample_size: int = 180,
    seed: int = 42,
) -> pd.DataFrame:
    """Select ~180 severe SLA-breach GPS points concentrated around high-density fault corridors.

    Computes local k-nearest spatial density among SLA-breach incidents so Single Linkage
    focuses on dense cascading crisis chains rather than isolated outlier calls,
    keeping runtime fast (< 0.05s) and map corridors razor-sharp.
    """
    breach_df = cleaned_df[cleaned_df[TARGET_COLUMN] == 1].copy().reset_index(drop=True)
    if len(breach_df) <= sample_size:
        return breach_df

    coords = breach_df[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    # Distance to 6th nearest crisis neighbor measures local corridor density
    k_ref = min(6, len(breach_df) - 1)
    kth_dist = np.partition(dists, k_ref, axis=1)[:, k_ref]

    # Take the top dense crisis points with slight deterministic tie-breaking
    rng = np.random.default_rng(seed)
    score = kth_dist + rng.uniform(0.0, 1e-6, size=len(kth_dist))
    top_idx = np.argsort(score)[:sample_size]
    return breach_df.iloc[top_idx].reset_index(drop=True)


def _label_kmeans_profiles(district_df: pd.DataFrame) -> Dict[int, str]:
    """Assign intuitive Turkish operational risk labels to K-Means district clusters."""
    cluster_means = (
        district_df.groupby("cluster")["sla_breach_rate"].mean().sort_values(ascending=False)
    )
    ordered_labels = [
        "Kritik Risk & Yaşlı Altyapı",
        "Yüksek Yoğunluklu Bölge",
        "Orta Riskli Geçiş Bölgesi",
        "Düşük Risk & Modern Altyapı",
    ]
    mapping: Dict[int, str] = {}
    for rank, cid in enumerate(cluster_means.index):
        mapping[int(cid)] = ordered_labels[min(rank, len(ordered_labels) - 1)]
    return mapping


def run_full_benchmark(
    faults_csv: Path | str = "data/urban_faults.csv",
    baskets_csv: Path | str = "data/crisis_baskets.csv",
    results_dir: Path | str = "results",
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Execute preprocessing, train all 10 algorithms, evaluate, and persist outputs."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_faults = pd.read_csv(faults_csv)
    baskets_df = pd.read_csv(baskets_csv)

    # 1. Clean full dataset for EDA, K-Means district profiles, and Single Linkage
    full_prep = UrbanDataPreprocessor(numeric_impute_strategy="median")
    cleaned_full_df, full_report = full_prep.fit_clean(raw_faults)

    # 2. Stratified 80/20 Train/Test split on raw data so preprocessing fits ONLY on Train
    train_raw, test_raw = train_test_split(
        raw_faults,
        test_size=0.20,
        random_state=seed,
        stratify=raw_faults[TARGET_COLUMN],
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    sup_prep = UrbanDataPreprocessor(numeric_impute_strategy="median")
    train_clean, _ = sup_prep.fit_clean(train_raw)
    test_clean = sup_prep.transform_clean(test_raw)
    sup_prep.fit_encoders(train_clean)

    y_train = train_clean[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = test_clean[TARGET_COLUMN].to_numpy(dtype=int)

    # Representations tailored to each algorithm family
    X_train_id3 = sup_prep.discretize_for_id3(train_clean)
    X_test_id3 = sup_prep.discretize_for_id3(test_clean)

    X_train_mixed = sup_prep.transform_mixed_dataframe(train_clean)
    X_test_mixed = sup_prep.transform_mixed_dataframe(test_clean)

    X_train_norm, encoded_feature_names = sup_prep.transform_numeric_matrix(train_clean)
    X_test_norm, _ = sup_prep.transform_numeric_matrix(test_clean)

    # 3. Train & Benchmark all 7 Classifiers
    classifier_metrics: List[Dict[str, Any]] = []
    trained_classifiers: Dict[str, Any] = {}
    decision_rules: Dict[str, List[str]] = {}
    feature_importances: Dict[str, List[Dict[str, Any]]] = {}

    # 3.1 ID3 (From Scratch - Discretized)
    t0 = time.perf_counter()
    id3_model = ID3Classifier(max_depth=5, min_samples_split=18, min_gain=0.002)
    id3_model.fit(X_train_id3, y_train)
    t_id3 = time.perf_counter() - t0
    y_pred_id3 = id3_model.predict(X_test_id3)
    y_prob_id3 = id3_model.predict_proba(X_test_id3)[:, 1]
    m_id3 = _evaluate_classifier(y_test, y_pred_id3, y_prob_id3, t_id3)
    m_id3.update({"model": "ID3 (Sıfırdan)", "family": "Sıfırdan Karar Ağacı", "data_mode": "Ayrıklaştırılmış (Kategorik)"})
    classifier_metrics.append(m_id3)
    trained_classifiers["ID3 (Sıfırdan)"] = id3_model
    decision_rules["ID3 (Sıfırdan)"] = id3_model.export_rules(max_rules=20, language="tr")

    # 3.2 C4.5 (From Scratch - Mixed Numeric + Categorical)
    t0 = time.perf_counter()
    c45_model = C45Classifier(
        max_depth=6,
        min_samples_split=18,
        min_samples_leaf=8,
        min_gain=0.002,
        categorical_features=CATEGORICAL_FEATURES,
    )
    c45_model.fit(X_train_mixed, y_train)
    t_c45 = time.perf_counter() - t0
    y_pred_c45 = c45_model.predict(X_test_mixed)
    y_prob_c45 = c45_model.predict_proba(X_test_mixed)[:, 1]
    m_c45 = _evaluate_classifier(y_test, y_pred_c45, y_prob_c45, t_c45)
    m_c45.update({"model": "C4.5 (Sıfırdan)", "family": "Sıfırdan Karar Ağacı", "data_mode": "Karma (Sayısal + Kategorik)"})
    classifier_metrics.append(m_c45)
    trained_classifiers["C4.5 (Sıfırdan)"] = c45_model
    decision_rules["C4.5 (Sıfırdan)"] = c45_model.export_rules(max_rules=20, language="tr")

    # 3.3 Twoing (From Scratch - Mandatory Binary Split)
    t0 = time.perf_counter()
    twoing_model = TwoingClassifier(
        max_depth=6,
        min_samples_split=18,
        min_samples_leaf=8,
        min_phi=0.005,
        categorical_features=CATEGORICAL_FEATURES,
    )
    twoing_model.fit(X_train_mixed, y_train)
    t_twoing = time.perf_counter() - t0
    y_pred_twoing = twoing_model.predict(X_test_mixed)
    y_prob_twoing = twoing_model.predict_proba(X_test_mixed)[:, 1]
    m_twoing = _evaluate_classifier(y_test, y_pred_twoing, y_prob_twoing, t_twoing)
    m_twoing.update({"model": "Twoing (Sıfırdan)", "family": "Sıfırdan Karar Ağacı", "data_mode": "Karma (İkili Bölünme)"})
    classifier_metrics.append(m_twoing)
    trained_classifiers["Twoing (Sıfırdan)"] = twoing_model
    decision_rules["Twoing (Sıfırdan)"] = twoing_model.export_rules(max_rules=20, language="tr")

    # 3.4 Gini / CART (From Scratch - Mandatory Binary Split)
    t0 = time.perf_counter()
    gini_model = GiniCARTClassifier(
        max_depth=6,
        min_samples_split=18,
        min_samples_leaf=8,
        min_impurity_decrease=0.001,
        categorical_features=CATEGORICAL_FEATURES,
    )
    gini_model.fit(X_train_mixed, y_train)
    t_gini = time.perf_counter() - t0
    y_pred_gini = gini_model.predict(X_test_mixed)
    y_prob_gini = gini_model.predict_proba(X_test_mixed)[:, 1]
    m_gini = _evaluate_classifier(y_test, y_pred_gini, y_prob_gini, t_gini)
    m_gini.update({"model": "Gini / CART (Sıfırdan)", "family": "Sıfırdan Karar Ağacı", "data_mode": "Karma (İkili Bölünme)"})
    classifier_metrics.append(m_gini)
    trained_classifiers["Gini / CART (Sıfırdan)"] = gini_model
    decision_rules["Gini / CART (Sıfırdan)"] = gini_model.export_rules(max_rules=20, language="tr")

    # 3.5 KNN (From Scratch - Min-Max Normalized, 1/d^2 Weighted + Unweighted reference)
    t0 = time.perf_counter()
    knn_weighted = KNNClassifier(n_neighbors=11, weighted=True)
    knn_weighted.fit(X_train_norm, y_train)
    t_knn = time.perf_counter() - t0
    y_pred_knn = knn_weighted.predict(X_test_norm)
    y_prob_knn = knn_weighted.predict_proba(X_test_norm)[:, 1]
    m_knn = _evaluate_classifier(y_test, y_pred_knn, y_prob_knn, t_knn)
    m_knn.update({"model": "KNN (Sıfırdan, 1/d²)", "family": "Sıfırdan Uzaklık Tabanlı", "data_mode": "Min-Max Normalize"})
    classifier_metrics.append(m_knn)
    trained_classifiers["KNN (Sıfırdan, 1/d²)"] = knn_weighted

    # Also fit an unweighted KNN for interactive comparison in the Simulator
    knn_uniform = KNNClassifier(n_neighbors=11, weighted=False)
    knn_uniform.fit(X_train_norm, y_train)
    y_pred_knn_u = knn_uniform.predict(X_test_norm)
    y_prob_knn_u = knn_uniform.predict_proba(X_test_norm)[:, 1]
    knn_uniform_metrics = _evaluate_classifier(y_test, y_pred_knn_u, y_prob_knn_u, t_knn)

    # 3.6 Random Forest (scikit-learn)
    t0 = time.perf_counter()
    rf_model = build_random_forest(random_state=seed)
    rf_model.fit(X_train_norm, y_train)
    t_rf = time.perf_counter() - t0
    y_pred_rf = rf_model.predict(X_test_norm)
    y_prob_rf = rf_model.predict_proba(X_test_norm)[:, 1]
    m_rf = _evaluate_classifier(y_test, y_pred_rf, y_prob_rf, t_rf)
    m_rf.update({"model": "Random Forest", "family": "Topluluk (Ensemble)", "data_mode": "Min-Max + One-Hot"})
    classifier_metrics.append(m_rf)
    trained_classifiers["Random Forest"] = rf_model
    feature_importances["Random Forest"] = extract_feature_importance(rf_model, encoded_feature_names, top_n=14)

    # 3.7 XGBoost
    t0 = time.perf_counter()
    xgb_model = build_xgboost(random_state=seed)
    xgb_model.fit(X_train_norm, y_train)
    t_xgb = time.perf_counter() - t0
    y_pred_xgb = xgb_model.predict(X_test_norm)
    y_prob_xgb = xgb_model.predict_proba(X_test_norm)[:, 1]
    m_xgb = _evaluate_classifier(y_test, y_pred_xgb, y_prob_xgb, t_xgb)
    m_xgb.update({"model": "XGBoost", "family": "Topluluk (Boosting)", "data_mode": "Min-Max + One-Hot"})
    classifier_metrics.append(m_xgb)
    trained_classifiers["XGBoost"] = xgb_model
    feature_importances["XGBoost"] = extract_feature_importance(xgb_model, encoded_feature_names, top_n=14)

    # 4. Algorithm 8: K-Means (From Scratch) on District Profiles
    t0 = time.perf_counter()
    district_profiles_df, X_district_scaled, district_cluster_cols = build_district_profile_table(cleaned_full_df)
    kmeans_model = KMeansScratch(n_clusters=4, max_iter=100, random_state=seed)
    kmeans_model.fit(X_district_scaled)
    t_kmeans = time.perf_counter() - t0

    district_profiles_df["cluster"] = kmeans_model.labels_
    cluster_name_map = _label_kmeans_profiles(district_profiles_df)
    district_profiles_df["cluster_label"] = district_profiles_df["cluster"].map(cluster_name_map)
    elbow_curve = compute_elbow_curve(X_district_scaled, k_values=(2, 3, 4, 5, 6, 7), random_state=seed)

    # 5. Algorithm 9: Single Linkage (From Scratch) on High-Risk GPS Coordinates
    t0 = time.perf_counter()
    corridor_sample_df = _select_high_risk_corridor_sample(cleaned_full_df, sample_size=180, seed=seed)
    gps_coords = corridor_sample_df[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    single_linkage_model = SingleLinkageScratch(n_clusters=5)
    single_linkage_model.fit(gps_coords)
    t_sl = time.perf_counter() - t0
    corridor_sample_df["corridor_cluster"] = single_linkage_model.labels_

    # 6. Algorithm 10: Apriori Association Rules (mlxtend)
    t0 = time.perf_counter()
    frequent_itemsets_df, apriori_rules_df = mine_domino_rules(
        baskets_df,
        min_support=0.03,
        min_confidence=0.40,
        min_lift=1.05,
        max_len=4,
    )
    t_apriori = time.perf_counter() - t0

    # 7. Assemble benchmark JSON summary
    benchmark_summary: Dict[str, Any] = {
        "dataset_summary": {
            "total_faults": int(len(cleaned_full_df)),
            "train_size": int(len(train_clean)),
            "test_size": int(len(test_clean)),
            "sla_breach_rate_pct": round(float(cleaned_full_df[TARGET_COLUMN].mean() * 100.0), 2),
            "avg_resolution_hours": round(float(cleaned_full_df["resolution_hours"].mean()), 2),
            "total_districts": int(cleaned_full_df["district"].nunique()),
            "total_crisis_baskets": int(len(baskets_df)),
        },
        "preprocessing_report": asdict(full_report),
        "classification_benchmark": classifier_metrics,
        "knn_uniform_reference": knn_uniform_metrics,
        "kmeans_summary": {
            "n_clusters": 4,
            "n_districts": int(len(district_profiles_df)),
            "n_iterations": int(kmeans_model.n_iter_),
            "final_sse": round(float(kmeans_model.inertia_), 6),
            "train_time_sec": round(float(t_kmeans), 4),
            "sse_history": kmeans_model.get_sse_history(),
            "elbow_curve": elbow_curve,
            "features_used": district_cluster_cols,
        },
        "single_linkage_summary": {
            "n_points": int(len(corridor_sample_df)),
            "default_n_clusters": 5,
            "train_time_sec": round(float(t_sl), 4),
            "cluster_sizes": {
                str(k): int(v)
                for k, v in corridor_sample_df["corridor_cluster"].value_counts().sort_index().items()
            },
        },
        "apriori_summary": {
            "n_baskets": int(len(baskets_df)),
            "n_frequent_itemsets": int(len(frequent_itemsets_df)),
            "n_rules": int(len(apriori_rules_df)),
            "train_time_sec": round(float(t_apriori), 4),
            "top_rules": [
                {
                    "rule": str(row["rule_str"]),
                    "support": round(float(row["support"]), 4),
                    "confidence": round(float(row["confidence"]), 4),
                    "lift": round(float(row["lift"]), 4),
                }
                for _, row in apriori_rules_df.head(8).iterrows()
            ],
        },
    }

    metrics_path = out_dir / "benchmark_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, ensure_ascii=False, indent=2)

    # 8. Persist rich model artifacts for instant Streamlit loading
    artifacts: Dict[str, Any] = {
        "preprocessor": sup_prep,
        "cleaned_faults": cleaned_full_df,
        "baskets_df": baskets_df,
        "classifiers": trained_classifiers,
        "knn_uniform": knn_uniform,
        "encoded_feature_names": encoded_feature_names,
        "decision_rules": decision_rules,
        "feature_importances": feature_importances,
        "district_profiles": district_profiles_df,
        "kmeans_model": kmeans_model,
        "elbow_curve": elbow_curve,
        "corridor_sample": corridor_sample_df,
        "single_linkage_model": single_linkage_model,
        "frequent_itemsets": frequent_itemsets_df,
        "apriori_rules": apriori_rules_df,
        "benchmark_summary": benchmark_summary,
    }

    artifacts_path = out_dir / "model_artifacts.pkl"
    with artifacts_path.open("wb") as f:
        pickle.dump(artifacts, f)

    return benchmark_summary, artifacts
