"""Synthetic urban fault and domino-effect crisis basket generator.

Generates deterministic (seed=42) municipal service request data modeled after
IBB 153 / NYC 311 fault logs (`data/urban_faults.csv`) and 24-hour district
crisis co-occurrence baskets (`data/crisis_baskets.csv`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DistrictProfile:
    """Geographic and infrastructure profile for a city district."""

    name: str
    lat: float
    lon: float
    avg_infra_age: float
    fault_weight: float
    base_team_load: float


# 20 realistic Istanbul districts with geographic coordinates and aging profiles
DISTRICT_PROFILES: List[DistrictProfile] = [
    DistrictProfile("Fatih", 41.0186, 28.9498, 54.0, 1.35, 76.0),
    DistrictProfile("Beyoğlu", 41.0370, 28.9770, 52.0, 1.25, 74.0),
    DistrictProfile("Beşiktaş", 41.0430, 29.0070, 44.0, 1.10, 68.0),
    DistrictProfile("Şişli", 41.0602, 28.9877, 46.0, 1.20, 72.0),
    DistrictProfile("Kadıköy", 40.9909, 29.0293, 45.0, 1.30, 70.0),
    DistrictProfile("Üsküdar", 41.0234, 29.0152, 47.0, 1.15, 69.0),
    DistrictProfile("Bakırköy", 40.9808, 28.8772, 42.0, 1.05, 64.0),
    DistrictProfile("Zeytinburnu", 40.9944, 28.9042, 48.0, 1.10, 73.0),
    DistrictProfile("Eyüpsultan", 41.0478, 28.9336, 43.0, 1.00, 66.0),
    DistrictProfile("Kağıthane", 41.0812, 28.9724, 38.0, 1.05, 71.0),
    DistrictProfile("Kartal", 40.8898, 29.1856, 35.0, 0.95, 61.0),
    DistrictProfile("Maltepe", 40.9339, 29.1310, 34.0, 0.95, 60.0),
    DistrictProfile("Pendik", 40.8753, 29.2333, 30.0, 1.00, 63.0),
    DistrictProfile("Ataşehir", 40.9833, 29.1167, 20.0, 0.85, 55.0),
    DistrictProfile("Başakşehir", 41.0936, 28.8020, 14.0, 0.80, 50.0),
    DistrictProfile("Beylikdüzü", 41.0010, 28.6410, 17.0, 0.85, 54.0),
    DistrictProfile("Avcılar", 40.9792, 28.7214, 39.0, 1.05, 68.0),
    DistrictProfile("Esenyurt", 41.0343, 28.6801, 24.0, 1.30, 80.0),
    DistrictProfile("Sarıyer", 41.1669, 29.0572, 33.0, 0.75, 52.0),
    DistrictProfile("Tuzla", 40.8167, 29.3000, 25.0, 0.75, 53.0),
]

FAULT_TYPES: List[str] = [
    "Su Patlağı",
    "Elektrik Kesintisi",
    "Mazgal Tıkanıklığı",
    "Trafik Sinyali",
    "Doğalgaz",
    "Yol Çökmesi",
]

WEATHER_CONDITIONS: List[str] = ["Açık", "Yağmurlu", "Fırtına", "Don"]

PRIORITY_LEVELS: List[str] = ["Düşük", "Orta", "Yüksek"]

# 5 geographically distinct linear infrastructure corridors across Istanbul
# (start_lat, start_lon, end_lat, end_lon, district_hint, fault_type)
# Single Linkage detects these elongated chains cleanly via minimum Euclidean distance.
FAULT_CORRIDORS: List[Tuple[float, float, float, float, str, str]] = [
    # 1. Historic Peninsula -> Golden Horn aging water main corridor
    (41.0050, 28.9200, 41.0420, 28.9620, "Fatih", "Su Patlağı"),
    # 2. Northern Bosphorus / Sariyer high-voltage power corridor
    (41.0900, 28.9950, 41.1750, 29.0550, "Sarıyer", "Elektrik Kesintisi"),
    # 3. Anatolian coastal storm-drain corridor (Kadikoy -> Maltepe)
    (40.9920, 29.0350, 40.9350, 29.1350, "Kadıköy", "Mazgal Tıkanıklığı"),
    # 4. Western D-100 transit & subsidence corridor (Avcilar -> Beylikduzu)
    (40.9780, 28.7350, 41.0080, 28.6350, "Avcılar", "Yol Çökmesi"),
    # 5. Eastern Kartal -> Pendik -> Tuzla industrial gas & utility line
    (40.8880, 29.1950, 40.8180, 29.3050, "Pendik", "Doğalgaz"),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_urban_faults(n_rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate realistic municipal fault dataset with subtle missingness and outliers.

    Args:
        n_rows: Number of fault records to synthesize.
        seed: Random seed for full reproducibility.

    Returns:
        DataFrame with urban fault records including embedded corridor patterns,
        realistic SLA breach dynamics, ~3% missing values, and ~1.5% outliers.
    """
    rng = np.random.default_rng(seed)

    profile_map: Dict[str, DistrictProfile] = {p.name: p for p in DISTRICT_PROFILES}
    district_names = [p.name for p in DISTRICT_PROFILES]
    district_probs = np.array([p.fault_weight for p in DISTRICT_PROFILES], dtype=float)
    district_probs /= district_probs.sum()

    # Reserve ~14% of faults to lie explicitly along linear utility corridors
    n_corridor = int(n_rows * 0.14)
    n_general = n_rows - n_corridor

    rows: List[Dict[str, object]] = []

    weather_probs = np.array([0.46, 0.28, 0.16, 0.10])
    base_fault_probs = np.array([0.23, 0.21, 0.20, 0.15, 0.10, 0.11])

    # 1. General urban faults distributed around district centers
    for idx in range(n_general):
        d_name = str(rng.choice(district_names, p=district_probs))
        prof = profile_map[d_name]

        lat = float(prof.lat + rng.normal(0.0, 0.011))
        lon = float(prof.lon + rng.normal(0.0, 0.014))

        weather = str(rng.choice(WEATHER_CONDITIONS, p=weather_probs))
        infra_age = float(np.clip(rng.normal(prof.avg_infra_age, 11.5), 2.0, 75.0))
        hour_of_day = int(rng.choice(np.arange(24), p=_hourly_distribution()))

        # Weather and infrastructure age realistically tilt fault type distribution
        f_probs = base_fault_probs.copy()
        if weather in ("Yağmurlu", "Fırtına"):
            f_probs[2] += 0.18  # Mazgal Tıkanıklığı
            f_probs[1] += 0.10  # Elektrik Kesintisi
        if weather == "Don":
            f_probs[0] += 0.22  # Su Patlağı
            f_probs[4] += 0.08  # Doğalgaz
        if infra_age > 42:
            f_probs[0] += 0.12  # Su Patlağı
            f_probs[5] += 0.10  # Yol Çökmesi
        f_probs /= f_probs.sum()
        fault_type = str(rng.choice(FAULT_TYPES, p=f_probs))

        # Team load depends on district baseline, severe weather, and peak hours
        load_shift = 0.0
        if weather == "Fırtına":
            load_shift += 16.0
        elif weather == "Don":
            load_shift += 13.0
        elif weather == "Yağmurlu":
            load_shift += 7.0
        if hour_of_day in (8, 9, 17, 18, 19, 20):
            load_shift += 8.0
        team_load = float(np.clip(rng.normal(prof.base_team_load + load_shift, 12.5), 10.0, 100.0))

        priority = _assign_priority(fault_type, weather, infra_age, rng)
        is_breach, res_hours = _simulate_sla_outcome(
            fault_type=fault_type,
            weather=weather,
            infra_age=infra_age,
            hour_of_day=hour_of_day,
            team_load=team_load,
            priority=priority,
            is_corridor=False,
            rng=rng,
        )

        rows.append(
            {
                "fault_id": f"FLT-{10001 + idx}",
                "district": d_name,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "fault_type": fault_type,
                "weather": weather,
                "infrastructure_age": round(infra_age, 1),
                "hour_of_day": hour_of_day,
                "team_load_pct": round(team_load, 1),
                "priority_level": priority,
                "resolution_hours": round(res_hours, 2),
                "is_sla_breach": int(is_breach),
            }
        )

    # 2. Corridor-aligned cascading faults (high-risk linear chains)
    for c_idx in range(n_corridor):
        corridor = FAULT_CORRIDORS[c_idx % len(FAULT_CORRIDORS)]
        s_lat, s_lon, e_lat, e_lon, d_hint, c_fault = corridor
        prof = profile_map[d_hint]

        # Parametric position along the line + tight perpendicular jitter
        t = float(rng.uniform(0.0, 1.0))
        lat = s_lat + t * (e_lat - s_lat) + float(rng.normal(0.0, 0.0016))
        lon = s_lon + t * (e_lon - s_lon) + float(rng.normal(0.0, 0.0018))

        # Assign nearest district by Euclidean distance for geographic consistency
        nearest_dist = min(
            DISTRICT_PROFILES,
            key=lambda p: (p.lat - lat) ** 2 + (p.lon - lon) ** 2,
        )
        d_name = nearest_dist.name

        weather = str(rng.choice(["Yağmurlu", "Fırtına", "Don", "Açık"], p=[0.30, 0.35, 0.25, 0.10]))
        infra_age = float(np.clip(rng.normal(max(prof.avg_infra_age, 44.0), 8.0), 22.0, 75.0))
        hour_of_day = int(rng.choice(np.arange(24), p=_hourly_distribution()))
        team_load = float(np.clip(rng.normal(82.0, 9.5), 40.0, 100.0))
        fault_type = c_fault if rng.random() < 0.78 else str(rng.choice(FAULT_TYPES))
        priority = _assign_priority(fault_type, weather, infra_age, rng, boost_high=True)

        is_breach, res_hours = _simulate_sla_outcome(
            fault_type=fault_type,
            weather=weather,
            infra_age=infra_age,
            hour_of_day=hour_of_day,
            team_load=team_load,
            priority=priority,
            is_corridor=True,
            rng=rng,
        )

        rows.append(
            {
                "fault_id": f"FLT-{10001 + n_general + c_idx}",
                "district": d_name,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "fault_type": fault_type,
                "weather": weather,
                "infrastructure_age": round(infra_age, 1),
                "hour_of_day": hour_of_day,
                "team_load_pct": round(team_load, 1),
                "priority_level": priority,
                "resolution_hours": round(res_hours, 2),
                "is_sla_breach": int(is_breach),
            }
        )

    df = pd.DataFrame(rows)

    # Shuffle deterministically and re-assign clean sequential IDs
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["fault_id"] = [f"FLT-{10001 + i}" for i in range(len(df))]

    # Inject controlled data imperfections (~3% missingness across selected columns)
    missing_cols = [
        "infrastructure_age",
        "team_load_pct",
        "weather",
        "priority_level",
        "resolution_hours",
    ]
    for col in missing_cols:
        mask = rng.random(len(df)) < 0.03
        df.loc[mask, col] = np.nan

    # Inject a small fraction (~1.2%) of realistic sensor/logging outliers
    n_outliers = max(10, int(len(df) * 0.012))
    out_age_idx = rng.choice(df.index, size=n_outliers, replace=False)
    df.loc[out_age_idx[: n_outliers // 2], "infrastructure_age"] = rng.uniform(125.0, 175.0, size=n_outliers // 2).round(1)
    df.loc[out_age_idx[n_outliers // 2 :], "infrastructure_age"] = rng.uniform(-12.0, -2.0, size=n_outliers - n_outliers // 2).round(1)

    out_load_idx = rng.choice(df.index, size=n_outliers, replace=False)
    df.loc[out_load_idx, "team_load_pct"] = rng.uniform(118.0, 155.0, size=n_outliers).round(1)

    out_res_idx = rng.choice(df.index, size=n_outliers, replace=False)
    df.loc[out_res_idx, "resolution_hours"] = rng.uniform(95.0, 165.0, size=n_outliers).round(2)

    return df


def _hourly_distribution() -> np.ndarray:
    """Return a realistic 24-hour municipal fault call probability distribution."""
    weights = np.array(
        [
            1.6, 1.3, 1.1, 1.0, 1.2, 1.8,
            3.0, 5.2, 6.8, 6.2, 5.0, 4.6,
            4.5, 4.6, 4.8, 5.2, 6.0, 7.2,
            7.5, 6.5, 5.0, 4.2, 3.6, 2.5,
        ],
        dtype=float,
    )
    return weights / weights.sum()


def _assign_priority(
    fault_type: str,
    weather: str,
    infra_age: float,
    rng: np.random.Generator,
    boost_high: bool = False,
) -> str:
    """Assign dispatch priority level based on fault severity and context."""
    score = 0.0
    if fault_type in ("Doğalgaz", "Yol Çökmesi"):
        score += 1.5
    elif fault_type in ("Su Patlağı", "Elektrik Kesintisi"):
        score += 0.9
    if weather in ("Fırtına", "Don"):
        score += 0.7
    if infra_age > 45:
        score += 0.4
    if boost_high:
        score += 0.5
    score += float(rng.normal(0.0, 0.75))

    if score >= 1.65:
        return "Yüksek"
    if score >= 0.55:
        return "Orta"
    return "Düşük"


def _simulate_sla_outcome(
    fault_type: str,
    weather: str,
    infra_age: float,
    hour_of_day: int,
    team_load: float,
    priority: str,
    is_corridor: bool,
    rng: np.random.Generator,
) -> Tuple[int, float]:
    """Simulate whether a fault breaches SLA (chronic crisis) and its resolution time."""
    fault_risk = {
        "Yol Çökmesi": 1.35,
        "Su Patlağı": 0.95,
        "Doğalgaz": 0.80,
        "Elektrik Kesintisi": 0.40,
        "Mazgal Tıkanıklığı": 0.15,
        "Trafik Sinyali": -0.55,
    }[fault_type]

    weather_risk = {
        "Açık": -0.90,
        "Yağmurlu": 0.25,
        "Fırtına": 1.35,
        "Don": 1.20,
    }[weather]

    priority_adj = {
        "Düşük": -0.35,
        "Orta": 0.15,
        "Yüksek": 0.55,
    }[priority]

    hour_risk = 0.50 if (hour_of_day in (7, 8, 9, 17, 18, 19, 20) or hour_of_day <= 4) else -0.25

    # Nonlinear interaction terms so tree & ensemble models shine alongside linear boundaries
    interaction = 0.0
    if weather == "Don" and fault_type == "Su Patlağı" and infra_age > 35:
        interaction += 1.45
    if weather == "Fırtına" and fault_type in ("Mazgal Tıkanıklığı", "Elektrik Kesintisi"):
        interaction += 1.15
    if team_load > 78 and infra_age > 40:
        interaction += 1.10

    logit = (
        -6.35
        + 0.058 * team_load
        + 0.044 * infra_age
        + fault_risk
        + weather_risk
        + priority_adj
        + hour_risk
        + interaction
        + (0.85 if is_corridor else 0.0)
        + float(rng.normal(0.0, 0.50))
    )

    prob = float(_sigmoid(np.array([logit]))[0])
    is_breach = int(rng.random() < prob)

    # SLA threshold conceptually around 12 hours; breaches resolve between 12 and 44 hours
    if is_breach == 1:
        res_hours = float(
            np.clip(
                12.5 + 0.14 * max(team_load - 45.0, 0.0) + 0.11 * infra_age + rng.exponential(5.5),
                12.1,
                48.0,
            )
        )
    else:
        res_hours = float(
            np.clip(
                2.0 + 0.05 * team_load + 0.04 * infra_age + rng.normal(1.5, 1.4),
                0.8,
                11.9,
            )
        )

    return is_breach, res_hours


def generate_crisis_baskets(n_baskets: int = 600, seed: int = 42) -> pd.DataFrame:
    """Generate 24-hour district crisis co-occurrence baskets for Apriori mining.

    Embeds realistic cascading urban domino patterns so Apriori discovers high-lift,
    actionable association rules alongside natural background noise.

    Args:
        n_baskets: Number of 24-hour district crisis baskets to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns `basket_id`, `district`, `window_start`, and `items`.
    """
    rng = np.random.default_rng(seed + 101)
    district_names = [p.name for p in DISTRICT_PROFILES]

    # (probability_weight, trigger_items, cascading_consequent_items, consequent_prob)
    domino_scenarios: List[Tuple[float, List[str], List[str], float]] = [
        (
            0.22,
            ["Fırtına", "Mazgal Tıkanıklığı"],
            ["Su Baskını", "Toplu Taşıma Gecikmesi"],
            0.86,
        ),
        (
            0.19,
            ["Don", "Eski Altyapı"],
            ["Su Patlağı", "Yol Çökmesi"],
            0.84,
        ),
        (
            0.17,
            ["Fırtına", "Elektrik Kesintisi"],
            ["Trafik Sinyali Arızası", "İletişim Kesintisi"],
            0.82,
        ),
        (
            0.15,
            ["Su Patlağı", "Yüksek Ekip Yoğunluğu"],
            ["Trafik Sıkışıklığı", "SLA İhlali"],
            0.85,
        ),
        (
            0.12,
            ["Yağmurlu", "Mazgal Tıkanıklığı"],
            ["Su Baskını", "Trafik Sıkışıklığı"],
            0.78,
        ),
        (
            0.08,
            ["Doğalgaz Kaçağı", "Eski Altyapı"],
            ["Bölgesel Tahliye", "Trafik Sıkışıklığı"],
            0.80,
        ),
        (
            0.07,
            ["Yol Çökmesi", "Yoğun Saat"],
            ["Toplu Taşıma Gecikmesi", "SLA İhlali"],
            0.83,
        ),
    ]

    scenario_weights = np.array([s[0] for s in domino_scenarios], dtype=float)
    scenario_weights /= scenario_weights.sum()

    ambient_items = [
        "Yüksek Ekip Yoğunluğu",
        "Yoğun Saat",
        "Eski Altyapı",
        "Yağmurlu",
        "Trafik Sıkışıklığı",
        "SLA İhlali",
        "Elektrik Kesintisi",
        "Su Patlağı",
        "Trafik Sinyali Arızası",
    ]

    start_date = datetime(2025, 1, 1, 0, 0, 0)
    records: List[Dict[str, str]] = []

    for i in range(n_baskets):
        d_name = str(rng.choice(district_names))
        window_dt = start_date + timedelta(hours=int(rng.integers(0, 365 * 24)))

        scenario_idx = int(rng.choice(len(domino_scenarios), p=scenario_weights))
        _, triggers, consequents, cons_prob = domino_scenarios[scenario_idx]

        basket_items = set(triggers)

        # Fire cascading consequents with high realistic probability
        if rng.random() < cons_prob:
            basket_items.update(consequents)
        else:
            # Partial cascade
            basket_items.add(consequents[int(rng.integers(0, len(consequents)))])

        # Occasionally add 1 secondary domino or ambient event
        if rng.random() < 0.35:
            basket_items.add(str(rng.choice(ambient_items)))
        if rng.random() < 0.14:
            basket_items.add(str(rng.choice(ambient_items)))

        records.append(
            {
                "basket_id": f"BSK-{1001 + i}",
                "district": d_name,
                "window_start": window_dt.strftime("%Y-%m-%d %H:00"),
                "items": ";".join(sorted(basket_items)),
            }
        )

    return pd.DataFrame(records)


def save_datasets(data_dir: Path | str = "data", seed: int = 42) -> Tuple[Path, Path]:
    """Generate and persist both CSV datasets to the target directory.

    Args:
        data_dir: Directory where CSV files will be written.
        seed: Random seed for deterministic generation.

    Returns:
        Tuple of `(urban_faults_path, crisis_baskets_path)`.
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    faults_df = generate_urban_faults(n_rows=2500, seed=seed)
    baskets_df = generate_crisis_baskets(n_baskets=600, seed=seed)

    faults_path = out_dir / "urban_faults.csv"
    baskets_path = out_dir / "crisis_baskets.csv"

    faults_df.to_csv(faults_path, index=False, encoding="utf-8-sig")
    baskets_df.to_csv(baskets_path, index=False, encoding="utf-8-sig")
    return faults_path, baskets_path


if __name__ == "__main__":
    f_path, b_path = save_datasets()
    print(f"Generated {f_path} and {b_path}")
