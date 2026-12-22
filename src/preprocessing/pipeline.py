"""Data cleaning, outlier clipping, Min-Max normalization, and ID3 discretization.

This module enforces strict train/test separation so imputation statistics,
outlier bounds, Min-Max scalers, and binning edges are fitted exclusively on
training partitions when preparing supervised models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Features available at dispatch time (resolution_hours is intentionally excluded
# from classification predictors to prevent post-hoc target leakage).
CATEGORICAL_FEATURES: List[str] = ["district", "fault_type", "weather", "priority_level"]
NUMERICAL_FEATURES: List[str] = [
    "latitude",
    "longitude",
    "infrastructure_age",
    "hour_of_day",
    "team_load_pct",
]
MODEL_FEATURES: List[str] = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN: str = "is_sla_breach"

# Physical domain bounds used before/alongside IQR clipping
DOMAIN_BOUNDS: Dict[str, Tuple[float, float]] = {
    "latitude": (40.75, 41.30),
    "longitude": (28.50, 29.45),
    "infrastructure_age": (1.0, 80.0),
    "hour_of_day": (0.0, 23.0),
    "team_load_pct": (0.0, 100.0),
    "resolution_hours": (0.25, 60.0),
}


@dataclass
class PreprocessingReport:
    """Audit summary capturing missing-value fills and outlier clippings."""

    total_rows: int = 0
    missing_before: Dict[str, int] = field(default_factory=dict)
    missing_after: Dict[str, int] = field(default_factory=dict)
    outliers_clipped: Dict[str, int] = field(default_factory=dict)


class MinMaxScalerScratch:
    """Min-Max normalizer implementing X_norm = (X - X_min) / (X_max - X_min)."""

    def __init__(self) -> None:
        self.min_: Optional[np.ndarray] = None
        self.max_: Optional[np.ndarray] = None
        self.range_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "MinMaxScalerScratch":
        """Learn column-wise minimum and maximum values from training data."""
        arr = np.asarray(X, dtype=np.float64)
        self.min_ = np.min(arr, axis=0)
        self.max_ = np.max(arr, axis=0)
        self.range_ = self.max_ - self.min_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply Min-Max scaling using learned training statistics."""
        if self.min_ is None or self.range_ is None:
            raise RuntimeError("MinMaxScalerScratch must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float64)
        safe_range = np.where(self.range_ == 0.0, 1.0, self.range_)
        scaled = (arr - self.min_) / safe_range
        return np.where(self.range_ == 0.0, 0.0, scaled)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit to data and immediately return normalized array."""
        return self.fit(X).transform(X)


class UrbanDataPreprocessor:
    """End-to-end preprocessing pipeline for heterogeneous data mining models.

    Provides tailored representations for:
      - Pure categorical ID3 (discretized/binned features)
      - Mixed numeric+categorical trees (C4.5, Twoing, Gini/CART)
      - Distance-based algorithms (KNN, K-Means, Single Linkage) via Min-Max scaling
      - Tree ensembles (Random Forest, XGBoost) via one-hot + normalized features
    """

    def __init__(self, numeric_impute_strategy: str = "median") -> None:
        if numeric_impute_strategy not in ("median", "mean"):
            raise ValueError("numeric_impute_strategy must be 'median' or 'mean'.")
        self.numeric_impute_strategy = numeric_impute_strategy
        self.numeric_fill_values_: Dict[str, float] = {}
        self.categorical_fill_values_: Dict[str, str] = {}
        self.clip_bounds_: Dict[str, Tuple[float, float]] = {}
        self.encoded_columns_: List[str] = []
        self.numeric_scaler_: MinMaxScalerScratch = MinMaxScalerScratch()
        self.full_scaler_: MinMaxScalerScratch = MinMaxScalerScratch()
        self.lat_median_: float = 41.01
        self.lon_median_: float = 28.98
        self.is_fitted_: bool = False

    def fit_clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, PreprocessingReport]:
        """Fit imputation and outlier bounds on `df` and return cleaned copy + audit report."""
        cleaned = df.copy()
        report = PreprocessingReport(total_rows=len(cleaned))
        report.missing_before = {
            col: int(cleaned[col].isna().sum()) for col in cleaned.columns if cleaned[col].isna().any()
        }

        numeric_cols = [c for c in NUMERICAL_FEATURES + ["resolution_hours"] if c in cleaned.columns]
        categorical_cols = [c for c in CATEGORICAL_FEATURES if c in cleaned.columns]

        # 1. Compute clipping bounds (intersection of IQR fences and physical domain bounds)
        for col in numeric_cols:
            series = pd.to_numeric(cleaned[col], errors="coerce")
            valid = series.dropna()
            q1 = float(valid.quantile(0.25))
            q3 = float(valid.quantile(0.75))
            iqr = q3 - q1
            iqr_low = q1 - 1.5 * iqr
            iqr_high = q3 + 1.5 * iqr
            dom_low, dom_high = DOMAIN_BOUNDS.get(col, (-np.inf, np.inf))
            low = max(dom_low, iqr_low) if np.isfinite(dom_low) else iqr_low
            high = min(dom_high, iqr_high) if np.isfinite(dom_high) else iqr_high
            # Keep full valid hour range 0..23 and latitude/longitude city bounds intact
            if col in ("hour_of_day", "latitude", "longitude"):
                low, high = dom_low, dom_high
            self.clip_bounds_[col] = (low, high)

            clipped_mask = (series < low) | (series > high)
            n_clipped = int(clipped_mask.sum())
            if n_clipped > 0:
                report.outliers_clipped[col] = n_clipped
            cleaned[col] = series.clip(lower=low, upper=high)

        # 2. Learn imputation statistics after clipping outliers
        for col in numeric_cols:
            if self.numeric_impute_strategy == "median":
                fill_val = float(cleaned[col].median())
            else:
                fill_val = float(cleaned[col].mean())
            self.numeric_fill_values_[col] = fill_val
            cleaned[col] = cleaned[col].fillna(fill_val)

        for col in categorical_cols:
            mode_series = cleaned[col].mode(dropna=True)
            fill_cat = str(mode_series.iloc[0]) if not mode_series.empty else "Bilinmiyor"
            self.categorical_fill_values_[col] = fill_cat
            cleaned[col] = cleaned[col].fillna(fill_cat).astype(str)

        self.lat_median_ = float(cleaned["latitude"].median())
        self.lon_median_ = float(cleaned["longitude"].median())

        report.missing_after = {
            col: int(cleaned[col].isna().sum()) for col in cleaned.columns if cleaned[col].isna().any()
        }
        return cleaned, report

    def transform_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned outlier bounds and imputation values to new data."""
        cleaned = df.copy()
        for col, (low, high) in self.clip_bounds_.items():
            if col in cleaned.columns:
                series = pd.to_numeric(cleaned[col], errors="coerce")
                cleaned[col] = series.clip(lower=low, upper=high)
        for col, fill_val in self.numeric_fill_values_.items():
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].fillna(fill_val)
        for col, fill_cat in self.categorical_fill_values_.items():
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].fillna(fill_cat).astype(str)
        return cleaned

    def fit_encoders(self, cleaned_train_df: pd.DataFrame) -> "UrbanDataPreprocessor":
        """Fit Min-Max scalers and one-hot schema on cleaned training features."""
        X_df = cleaned_train_df[MODEL_FEATURES].copy()
        encoded = pd.get_dummies(X_df, columns=CATEGORICAL_FEATURES, dtype=float)
        self.encoded_columns_ = list(encoded.columns)
        self.full_scaler_.fit(encoded.to_numpy(dtype=np.float64))
        self.numeric_scaler_.fit(X_df[NUMERICAL_FEATURES].to_numpy(dtype=np.float64))
        self.is_fitted_ = True
        return self

    def transform_numeric_matrix(self, cleaned_df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Return Min-Max normalized one-hot + numerical matrix for KNN, RF, and XGBoost."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit_encoders() before transform_numeric_matrix().")
        X_df = cleaned_df[MODEL_FEATURES].copy()
        encoded = pd.get_dummies(X_df, columns=CATEGORICAL_FEATURES, dtype=float)
        encoded = encoded.reindex(columns=self.encoded_columns_, fill_value=0.0)
        X_norm = self.full_scaler_.transform(encoded.to_numpy(dtype=np.float64))
        return X_norm, list(self.encoded_columns_)

    def transform_mixed_dataframe(self, cleaned_df: pd.DataFrame) -> pd.DataFrame:
        """Return clean mixed-type DataFrame for C4.5, Twoing, and Gini/CART."""
        X_df = cleaned_df[MODEL_FEATURES].copy()
        for col in CATEGORICAL_FEATURES:
            X_df[col] = X_df[col].astype(str)
        for col in NUMERICAL_FEATURES:
            X_df[col] = pd.to_numeric(X_df[col], errors="coerce").astype(float)
        return X_df

    def discretize_for_id3(self, cleaned_df: pd.DataFrame) -> pd.DataFrame:
        """Discretize numerical attributes into interpretable categorical bins for ID3.

        ID3 operates strictly on discrete/categorical attributes, so continuous
        columns are binned into domain-meaningful buckets.
        """
        out = pd.DataFrame(index=cleaned_df.index)
        for col in CATEGORICAL_FEATURES:
            out[col] = cleaned_df[col].astype(str)

        out["infrastructure_age_bin"] = pd.cut(
            cleaned_df["infrastructure_age"],
            bins=[-np.inf, 20.0, 35.0, 50.0, np.inf],
            labels=["Yeni (<=20y)", "Orta (21-35y)", "Eski (36-50y)", "Kritik (50+y)"],
        ).astype(str)

        out["team_load_bin"] = pd.cut(
            cleaned_df["team_load_pct"],
            bins=[-np.inf, 55.0, 72.0, 85.0, np.inf],
            labels=["Düşük (<=55%)", "Orta (56-72%)", "Yüksek (73-85%)", "Kritik (85%+)"],
        ).astype(str)

        out["hour_bin"] = cleaned_df["hour_of_day"].apply(_bin_hour_of_day)

        # Geographic zone based on Istanbul Bosphorus meridian (~29.02) and north/south split
        out["city_side"] = np.where(cleaned_df["longitude"] >= 29.01, "Anadolu Yakası", "Avrupa Yakası")
        out["lat_zone"] = np.where(cleaned_df["latitude"] >= self.lat_median_, "Kuzey Hattı", "Güney Hattı")

        return out

    def build_single_sample_df(self, sample: Dict[str, Any]) -> pd.DataFrame:
        """Build a single-row cleaned DataFrame from UI simulator inputs."""
        df = pd.DataFrame([sample])
        return self.transform_clean(df)


def _bin_hour_of_day(hour: float) -> str:
    """Map hour of day (0-23) to municipal operational shift periods."""
    h = int(round(hour))
    if 0 <= h <= 5:
        return "Gece (00-05)"
    if 6 <= h <= 9:
        return "Sabah Yoğun (06-09)"
    if 10 <= h <= 16:
        return "Gündüz (10-16)"
    if 17 <= h <= 20:
        return "Akşam Yoğun (17-20)"
    return "Geç Akşam (21-23)"


def build_district_profile_table(cleaned_df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Aggregate district-level fault metrics and return Min-Max scaled matrix for K-Means.

    Features per district:
      - `fault_count`: Total number of faults
      - `avg_infra_age`: Mean infrastructure age (years)
      - `avg_resolution_hours`: Mean resolution duration (hours)
      - `sla_breach_rate`: Share of faults breaching SLA (%)
      - `avg_team_load`: Mean crew load (%)
    """
    agg = (
        cleaned_df.groupby("district", as_index=False)
        .agg(
            fault_count=("fault_id", "count"),
            avg_infra_age=("infrastructure_age", "mean"),
            avg_resolution_hours=("resolution_hours", "mean"),
            sla_breach_rate=("is_sla_breach", lambda s: float(s.mean() * 100.0)),
            avg_team_load=("team_load_pct", "mean"),
            center_lat=("latitude", "mean"),
            center_lon=("longitude", "mean"),
        )
        .sort_values("district")
        .reset_index(drop=True)
    )

    cluster_cols = [
        "fault_count",
        "avg_infra_age",
        "avg_resolution_hours",
        "sla_breach_rate",
        "avg_team_load",
    ]
    scaler = MinMaxScalerScratch()
    X_scaled = scaler.fit_transform(agg[cluster_cols].to_numpy(dtype=np.float64))
    return agg, X_scaled, cluster_cols
