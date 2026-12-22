"""Smart City Command Center — Streamlit Interactive Dashboard.

Şehir İçi 'Domino Etkisi' Kriz ve Arıza Öngörü Sistemi
(Urban Domino-Effect Crisis & Fault Prediction System)
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram

from src.data.generate_data import DISTRICT_PROFILES, FAULT_TYPES, PRIORITY_LEVELS, WEATHER_CONDITIONS

# ---------------------------------------------------------------------------
# Page Configuration & Smart City Dark Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Şehir İçi Domino Etkisi Kriz Komuta Merkezi",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #111c33 0%, #0b1120 55%, #070b14 100%);
        color: #E2E8F0;
    }
    .command-header {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.16), rgba(99, 102, 241, 0.12));
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
    }
    .command-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .command-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: rgba(19, 28, 49, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid #00D4FF;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
    }
    .kpi-card.alert {
        border-top-color: #F43F5E;
    }
    .kpi-card.warn {
        border-top-color: #F59E0B;
    }
    .kpi-card.ok {
        border-top-color: #10B981;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    .rule-box {
        background: #0F172A;
        border-left: 3px solid #00D4FF;
        border-radius: 6px;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.45rem;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.84rem;
        color: #CBD5E1;
    }
    .algo-card {
        background: rgba(19, 28, 49, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.9rem;
    }
    .badge-scratch {
        display: inline-block;
        background: rgba(0, 212, 255, 0.16);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-lib {
        display: inline-block;
        background: rgba(168, 85, 247, 0.16);
        color: #C084FC;
        border: 1px solid rgba(192, 132, 252, 0.4);
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.75rem;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"
DARK_PAPER_BG = "rgba(19, 28, 49, 0.0)"
DARK_PLOT_BG = "rgba(15, 23, 42, 0.55)"

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_PATH = ROOT_DIR / "results" / "model_artifacts.pkl"


@st.cache_resource(show_spinner="Model çıktıları yükleniyor...")
def load_artifacts(path: Path) -> Dict[str, Any]:
    """Load precomputed models, metrics, and datasets for instant dashboard startup."""
    if not path.exists():
        from src.data.generate_data import save_datasets
        from src.evaluation.benchmark import run_full_benchmark

        faults_csv, baskets_csv = save_datasets(data_dir=ROOT_DIR / "data", seed=42)
        _, artifacts = run_full_benchmark(
            faults_csv=faults_csv,
            baskets_csv=baskets_csv,
            results_dir=ROOT_DIR / "results",
            seed=42,
        )
        return artifacts

    with path.open("rb") as f:
        return pickle.load(f)


def render_kpi_card(label: str, value: str, sub: str, variant: str = "") -> None:
    """Render a styled dark KPI card."""
    cls = f"kpi-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 420) -> go.Figure:
    """Apply consistent dark command-center styling to any Plotly figure."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=DARK_PAPER_BG,
        plot_bgcolor=DARK_PLOT_BG,
        height=height,
        margin=dict(l=20, r=20, t=48, b=25),
        font=dict(color="#E2E8F0"),
        legend=dict(bgcolor="rgba(15, 23, 42, 0.65)", bordercolor="rgba(148,163,184,0.2)", borderwidth=1),
    )
    return fig


def build_plotly_dendrogram(linkage_matrix: np.ndarray, color_threshold: float) -> go.Figure:
    """Convert a Single Linkage matrix into an interactive dark-theme Plotly dendrogram."""
    ddata = scipy_dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=32,
        color_threshold=color_threshold,
        no_plot=True,
    )
    fig = go.Figure()
    color_palette = {
        "C0": "#00D4FF",
        "C1": "#F43F5E",
        "C2": "#10B981",
        "C3": "#F59E0B",
        "C4": "#A855F7",
        "C5": "#EC4899",
        "C6": "#38BDF8",
    }
    for xs, ys, col in zip(ddata["icoord"], ddata["dcoord"], ddata["color_list"]):
        line_col = color_palette.get(col, "#38BDF8")
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=line_col, width=2.0),
                hoverinfo="y",
                showlegend=False,
            )
        )
    fig.add_hline(
        y=color_threshold,
        line_dash="dash",
        line_color="#F43F5E",
        annotation_text=f"Kesim Eşiği (d = {color_threshold:.4f})",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Single Linkage Hiyerarşik Dendrogram (Son 32 Birleşim)",
        xaxis=dict(title="Birleştirilen Kriz Kümesi / Yapraklar", showticklabels=False, showgrid=False),
        yaxis=dict(title="Öklid GPS Birleşim Mesafesi", gridcolor="rgba(148,163,184,0.12)"),
    )
    return style_plotly(fig, height=400)


def build_domino_network_graph(rules_df: pd.DataFrame, top_n: int = 18) -> go.Figure:
    """Create a directed domino-cascade network graph from filtered Apriori rules."""
    sub = rules_df.head(top_n)
    if sub.empty:
        fig = go.Figure()
        fig.add_annotation(text="Seçili eşiklere uyan kural bulunamadı.", showarrow=False)
        return style_plotly(fig, height=420)

    # Extract unique item nodes and pairwise directed edges
    nodes_set = set()
    edge_map: Dict[tuple[str, str], Dict[str, float]] = {}
    for _, row in sub.iterrows():
        ants = row["antecedents_list"]
        cons = row["consequents_list"]
        for a in ants:
            nodes_set.add(a)
        for c in cons:
            nodes_set.add(c)
        for a in ants:
            for c in cons:
                key = (a, c)
                if key not in edge_map or row["lift"] > edge_map[key]["lift"]:
                    edge_map[key] = {
                        "lift": float(row["lift"]),
                        "confidence": float(row["confidence"]),
                        "support": float(row["support"]),
                    }

    nodes = sorted(nodes_set)
    n_nodes = len(nodes)
    pos = {
        node: (math.cos(2.0 * math.pi * i / n_nodes), math.sin(2.0 * math.pi * i / n_nodes))
        for i, node in enumerate(nodes)
    }

    fig = go.Figure()

    # Draw edges with midpoint hover tooltips and directional arrows via annotations
    annotations = []
    mid_x, mid_y, mid_text = [], [], []
    for (src, dst), metrics in edge_map.items():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        width = min(5.0, max(1.2, metrics["lift"] * 1.1))
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color="rgba(56, 189, 248, 0.45)"),
                hoverinfo="none",
                showlegend=False,
            )
        )
        # Arrow slightly before destination node center
        ax = x0 + 0.15 * (x1 - x0)
        ay = y0 + 0.15 * (y1 - y0)
        bx = x0 + 0.86 * (x1 - x0)
        by = y0 + 0.86 * (y1 - y0)
        annotations.append(
            dict(
                ax=ax,
                ay=ay,
                x=bx,
                y=by,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.1,
                arrowwidth=1.4,
                arrowcolor="#38BDF8",
            )
        )
        mid_x.append((x0 + x1) / 2.0)
        mid_y.append((y0 + y1) / 2.0)
        mid_text.append(
            f"<b>{src} → {dst}</b><br>Lift: {metrics['lift']:.2f} | "
            f"Confidence: %{metrics['confidence'] * 100:.1f} | Support: %{metrics['support'] * 100:.1f}"
        )

    fig.add_trace(
        go.Scatter(
            x=mid_x,
            y=mid_y,
            mode="markers",
            marker=dict(size=8, color="rgba(0,0,0,0)"),
            hovertext=mid_text,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Compute node degrees to scale marker sizes
    out_deg = {n: 0 for n in nodes}
    in_deg = {n: 0 for n in nodes}
    for src, dst in edge_map:
        out_deg[src] += 1
        in_deg[dst] += 1

    node_x = [pos[n][0] for n in nodes]
    node_y = [pos[n][1] for n in nodes]
    node_sizes = [22 + 4 * (out_deg[n] + in_deg[n]) for n in nodes]
    node_colors = [
        "#F43F5E" if out_deg[n] > in_deg[n] else ("#F59E0B" if out_deg[n] == in_deg[n] else "#00D4FF")
        for n in nodes
    ]
    node_hover = [
        f"<b>{n}</b><br>Tetiklediği Olay: {out_deg[n]}<br>Tetiklendiği Olay: {in_deg[n]}"
        for n in nodes
    ]

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=nodes,
            textposition="top center",
            textfont=dict(size=11, color="#F8FAFC"),
            marker=dict(size=node_sizes, color=node_colors, line=dict(width=2, color="#0B1120")),
            hovertext=node_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title="Domino Etkisi Arıza Tetiklenme Ağı (Kırmızı: Ana Tetikleyici | Mavi: Zincirleme Sonuç)",
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.35, 1.35]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.28, 1.28]),
    )
    return style_plotly(fig, height=470)


# ---------------------------------------------------------------------------
# Load Artifacts & Sidebar Telemetry
# ---------------------------------------------------------------------------
artifacts = load_artifacts(ARTIFACTS_PATH)
summary: Dict[str, Any] = artifacts["benchmark_summary"]
cleaned_df: pd.DataFrame = artifacts["cleaned_faults"]
bench_df = pd.DataFrame(summary["classification_benchmark"])
best_row = bench_df.sort_values("f1_score", ascending=False).iloc[0]

with st.sidebar:
    st.markdown("### Komuta Merkezi Telemetrisi")
    st.caption("Yerel Ortam | Deterministik Seed: 42 | API Anahtarsız")
    st.divider()
    ds = summary["dataset_summary"]
    st.metric("Toplam Arıza Kaydı", f"{ds['total_faults']:,}")
    st.metric("Eğitim / Test Ayrımı", f"{ds['train_size']} / {ds['test_size']} (%80/%20)")
    st.metric("Kriz Sepeti (Apriori)", f"{ds['total_crisis_baskets']:,} sepet")
    st.metric("En İyi F1-Score", f"{best_row['f1_score']:.4f}", delta=str(best_row["model"]))

    st.divider()
    st.markdown("#### Ön İşleme Denetimi")
    prep_rep = summary["preprocessing_report"]
    total_missing = sum(prep_rep["missing_before"].values())
    total_clipped = sum(prep_rep["outliers_clipped"].values())
    st.write(f"- Doldurulan eksik hücre: **{total_missing}**")
    st.write(f"- Kırpılan aykırı değer: **{total_clipped}**")
    st.write("- Uzaklık modelleri: **Min-Max [0, 1]**")
    st.write("- ID3 dönüşümü: **Ayrıklaştırma (Binning)**")

    st.divider()
    st.markdown("#### Aktif 10 Algoritma")
    st.markdown(
        """
        **Sıfırdan (Saf Python/NumPy):**
        1. ID3 (Entropi & Bilgi Kazancı)
        2. C4.5 (Sayısal Eşik & Karma)
        3. Twoing (İkili Bölünme $\\Phi$)
        4. Gini / CART (İkili Kirlilik)
        5. KNN ($1/d^2$ & Çoğunluk)
        6. K-Means (İteratif $E^2$)
        7. Single Linkage (Koridor Zinciri)

        **Kütüphane Tabanlı:**
        8. Random Forest (`scikit-learn`)
        9. XGBoost (`xgboost`)
        10. Apriori (`mlxtend`)
        """
    )

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="command-header">
        <p class="command-title">Şehir İçi "Domino Etkisi" Kriz ve Arıza Öngörü Sistemi</p>
        <p class="command-subtitle">
            Akıllı Şehir Komuta Merkezi • İBB 153 / NYC 311 Tarzı Çoklu Altyapı Arıza Analitiği •
            7 Sıfırdan + 3 Kütüphane Tabanlı = 10 Veri Madenciliği Algoritması
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Genel Bakış & Şehir Haritası",
        "Sınıflandırma Arenası (7 Algoritma)",
        "Kümeleme & Arıza Koridorları",
        "Domino Etkisi (Apriori)",
        "Algoritma Laboratuvarı (Matematiksel Detaylar)",
    ]
)

# ===========================================================================
# TAB 1: OVERVIEW & INTERACTIVE CITY MAP
# ===========================================================================
with tab1:
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Toplam Arıza Çağrısı", f"{ds['total_faults']:,}", f"{ds['total_districts']} İstanbul ilçesi")
    with k2:
        render_kpi_card("SLA İhlal / Kriz Oranı", f"%{ds['sla_breach_rate_pct']:.1f}", "Kronik kriz sınıfı (1)", "alert")
    with k3:
        render_kpi_card("Ort. Çözüm Süresi", f"{ds['avg_resolution_hours']:.1f} sa", "Aykırı değerler kırpılmış", "warn")
    with k4:
        render_kpi_card("Lider Sınıflandırıcı", f"{best_row['f1_score']:.3f} F1", str(best_row["model"]), "ok")
    with k5:
        render_kpi_card("Domino Kural Sayısı", f"{summary['apriori_summary']['n_rules']}", "Apriori zincirleme kuralı")

    st.markdown("### İnteraktif Şehir Arıza Yoğunluk ve Kriz Haritası")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        sel_faults = st.multiselect("Arıza Tipi Filtresi", options=FAULT_TYPES, default=FAULT_TYPES)
    with f_col2:
        sel_weathers = st.multiselect("Hava Durumu Filtresi", options=WEATHER_CONDITIONS, default=WEATHER_CONDITIONS)
    with f_col3:
        sla_filter = st.selectbox("SLA Durumu", options=["Tümü", "Sadece SLA İhlali / Kriz (1)", "Sadece Zamanında Çözülen (0)"])

    map_df = cleaned_df[
        cleaned_df["fault_type"].isin(sel_faults) & cleaned_df["weather"].isin(sel_weathers)
    ].copy()
    if sla_filter == "Sadece SLA İhlali / Kriz (1)":
        map_df = map_df[map_df["is_sla_breach"] == 1]
    elif sla_filter == "Sadece Zamanında Çözülen (0)":
        map_df = map_df[map_df["is_sla_breach"] == 0]

    map_df["Durum"] = np.where(map_df["is_sla_breach"] == 1, "SLA İhlali / Kriz", "Zamanında Çözüldü")

    map_fig = px.scatter_map(
        map_df,
        lat="latitude",
        lon="longitude",
        color="Durum",
        color_discrete_map={"SLA İhlali / Kriz": "#F43F5E", "Zamanında Çözüldü": "#00D4FF"},
        size="team_load_pct",
        size_max=11,
        opacity=0.72,
        zoom=9.6,
        center={"lat": 41.005, "lon": 28.98},
        hover_name="fault_id",
        hover_data={
            "district": True,
            "fault_type": True,
            "weather": True,
            "infrastructure_age": True,
            "team_load_pct": True,
            "resolution_hours": True,
            "latitude": False,
            "longitude": False,
        },
        map_style="carto-darkmatter",
        title=f"İstanbul Altyapı Arıza ve Kriz Dağılımı ({len(map_df):,} Kayıt)",
    )
    map_fig.update_layout(height=490, margin=dict(l=0, r=0, t=42, b=0), paper_bgcolor=DARK_PAPER_BG)
    st.plotly_chart(map_fig, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        ft_summary = (
            cleaned_df.groupby("fault_type", as_index=False)
            .agg(Toplam=("fault_id", "count"), Kriz_Orani=("is_sla_breach", lambda s: s.mean() * 100.0))
            .sort_values("Kriz_Orani", ascending=True)
        )
        fig_ft = px.bar(
            ft_summary,
            x="Kriz_Orani",
            y="fault_type",
            orientation="h",
            color="Kriz_Orani",
            color_continuous_scale="Reds",
            text=ft_summary["Kriz_Orani"].map(lambda v: f"%{v:.1f}"),
            labels={"Kriz_Orani": "SLA İhlal Oranı (%)", "fault_type": "Arıza Tipi"},
            title="Arıza Tipine Göre SLA İhlali / Kriz Oranı (%)",
        )
        fig_ft.update_coloraxes(showscale=False)
        st.plotly_chart(style_plotly(fig_ft, height=360), width="stretch")

    with c_right:
        heat_df = (
            cleaned_df.pivot_table(
                index="weather",
                columns="priority_level",
                values="is_sla_breach",
                aggfunc="mean",
            )
            .reindex(index=WEATHER_CONDITIONS, columns=PRIORITY_LEVELS)
            * 100.0
        )
        fig_heat = px.imshow(
            heat_df,
            text_auto=".1f",
            color_continuous_scale="Inferno",
            labels=dict(x="Öncelik Seviyesi", y="Hava Durumu", color="Kriz %"),
            title="Hava Durumu × Öncelik Matrisi (SLA İhlal %)",
        )
        st.plotly_chart(style_plotly(fig_heat, height=360), width="stretch")

    with st.expander("Temizlenmiş Veri Seti Örneği ve Ön İşleme Raporu"):
        rep_c1, rep_c2 = st.columns(2)
        with rep_c1:
            st.markdown("**Eksik Veri Doldurma (Sayısal: Medyan, Kategorik: Mod)**")
            st.json(prep_rep["missing_before"])
        with rep_c2:
            st.markdown("**Aykırı Değer Kırpma (IQR + Alan Sınırları)**")
            st.json(prep_rep["outliers_clipped"])
        st.dataframe(cleaned_df.head(20), width="stretch")

# ===========================================================================
# TAB 2: CLASSIFICATION ARENA (7 ALGORITHMS)
# ===========================================================================
with tab2:
    st.markdown("### 7 Sınıflandırma Algoritması Benchmark Kıyaslaması (Stratified %80 / %20)")

    display_bench = bench_df[
        ["model", "family", "data_mode", "accuracy", "precision", "recall", "f1_score", "roc_auc", "train_time_sec"]
    ].rename(
        columns={
            "model": "Algoritma",
            "family": "Algoritma Ailesi",
            "data_mode": "Veri Temsili",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
            "train_time_sec": "Eğitim Süresi (sn)",
        }
    )
    st.dataframe(
        display_bench.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], color="#0E7490"
        ).format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "Eğitim Süresi (sn)": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    chart_c1, chart_c2 = st.columns([1.6, 1.0])
    with chart_c1:
        melted = bench_df.melt(
            id_vars=["model"],
            value_vars=["accuracy", "f1_score", "roc_auc"],
            var_name="Metrik",
            value_name="Skor",
        )
        melted["Metrik"] = melted["Metrik"].map(
            {"accuracy": "Accuracy", "f1_score": "F1-Score", "roc_auc": "ROC-AUC"}
        )
        fig_bench = px.bar(
            melted,
            x="model",
            y="Skor",
            color="Metrik",
            barmode="group",
            color_discrete_sequence=["#00D4FF", "#10B981", "#A855F7"],
            title="Sınıflandırma Performans Kıyaslaması (Accuracy, F1-Score, ROC-AUC)",
            labels={"model": "Algoritma", "Skor": "Skor (0 - 1)"},
        )
        fig_bench.update_yaxes(range=[0.5, 1.0])
        st.plotly_chart(style_plotly(fig_bench, height=390), width="stretch")

    with chart_c2:
        fig_time = px.bar(
            bench_df.sort_values("train_time_sec", ascending=True),
            x="train_time_sec",
            y="model",
            orientation="h",
            color="train_time_sec",
            color_continuous_scale="Tealgrn",
            text=bench_df.sort_values("train_time_sec", ascending=True)["train_time_sec"].map(lambda v: f"{v:.3f}s"),
            title="Eğitim Süresi Kıyaslaması (Saniye)",
            labels={"train_time_sec": "Süre (sn)", "model": "Algoritma"},
        )
        fig_time.update_coloraxes(showscale=False)
        st.plotly_chart(style_plotly(fig_time, height=390), width="stretch")

    st.divider()
    st.markdown("### Model Detay İnceleme: Confusion Matrix, Karar Kuralları ve Özellik Önemi")
    model_names = list(artifacts["classifiers"].keys())
    selected_model_name = st.selectbox("İncelenecek Sınıflandırma Modelini Seçin", options=model_names, index=0)
    selected_metrics = bench_df[bench_df["model"] == selected_model_name].iloc[0]

    det_left, det_right = st.columns([1.0, 1.4])
    with det_left:
        cm = np.array(selected_metrics["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Tahmin: Zamanında (0)", "Tahmin: SLA İhlali (1)"],
            y=["Gerçek: Zamanında (0)", "Gerçek: SLA İhlali (1)"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — {selected_model_name}",
        )
        fig_cm.update_coloraxes(showscale=False)
        st.plotly_chart(style_plotly(fig_cm, height=360), width="stretch")

    with det_right:
        if selected_model_name in artifacts["decision_rules"]:
            st.markdown(f"#### {selected_model_name} — Öğrenilen EĞER-İSE (IF-THEN) Karar Kuralları")
            rules_list: List[str] = artifacts["decision_rules"][selected_model_name]
            n_show = st.slider("Gösterilecek kural sayısı", min_value=5, max_value=len(rules_list), value=min(10, len(rules_list)))
            for idx, rule_txt in enumerate(rules_list[:n_show], start=1):
                st.markdown(f'<div class="rule-box"><b>#{idx}</b> {rule_txt}</div>', unsafe_allow_html=True)
        elif selected_model_name in artifacts["feature_importances"]:
            fi_df = pd.DataFrame(artifacts["feature_importances"][selected_model_name]).sort_values("importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale="Plasma",
                title=f"{selected_model_name} — En Önemli 14 Özellik (Feature Importance)",
                labels={"importance": "Önem Skoru", "feature": "Özellik"},
            )
            fig_fi.update_coloraxes(showscale=False)
            st.plotly_chart(style_plotly(fig_fi, height=390), width="stretch")
        else:
            st.markdown("#### KNN Oylama Modu Kıyaslaması: Ağırlıklı ($1/d^2$) vs Standart Çoğunluk")
            knn_u = summary["knn_uniform_reference"]
            comp_knn = pd.DataFrame(
                [
                    {
                        "Oylama Modu": "Ağırlıklı Oylama (1 / d²)",
                        "Accuracy": selected_metrics["accuracy"],
                        "Precision": selected_metrics["precision"],
                        "Recall": selected_metrics["recall"],
                        "F1-Score": selected_metrics["f1_score"],
                        "ROC-AUC": selected_metrics["roc_auc"],
                    },
                    {
                        "Oylama Modu": "Standart Çoğunluk (Uniform)",
                        "Accuracy": knn_u["accuracy"],
                        "Precision": knn_u["precision"],
                        "Recall": knn_u["recall"],
                        "F1-Score": knn_u["f1_score"],
                        "ROC-AUC": knn_u["roc_auc"],
                    },
                ]
            )
            st.dataframe(comp_knn, width="stretch", hide_index=True)
            st.info(
                "Min-Max normalize uzayda Öklid mesafesi kullanıldığında $1/d^2$ ağırlıklandırması, "
                "sorgu noktasına çok yakın kritik komşulara daha yüksek oy ağırlığı vererek sınır bölgelerde kararlılığı artırır."
            )

    st.divider()
    st.markdown("### Canlı Kriz Simülatörü — 7 Algoritmadan Anlık SLA İhlali Öngörüsü")
    district_lookup = {p.name: p for p in DISTRICT_PROFILES}

    sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
    with sim_c1:
        sim_district = st.selectbox("İlçe", options=[p.name for p in DISTRICT_PROFILES], index=0)
        sim_fault_type = st.selectbox("Arıza Tipi", options=FAULT_TYPES, index=0)
    with sim_c2:
        sim_weather = st.selectbox("Hava Durumu", options=WEATHER_CONDITIONS, index=2)
        sim_priority = st.selectbox("Öncelik Seviyesi", options=PRIORITY_LEVELS, index=2)
    with sim_c3:
        sim_age = st.slider("Altyapı Yaşı (Yıl)", min_value=2, max_value=75, value=52)
        sim_hour = st.slider("Arıza Saati (0-23)", min_value=0, max_value=23, value=18)
    with sim_c4:
        sim_load = st.slider("Ekip Doluluk Oranı (%)", min_value=10, max_value=100, value=88)
        knn_use_weighted = st.checkbox("KNN: 1/d² Ağırlıklı Oylama Kullan", value=True)

    d_prof = district_lookup[sim_district]
    sample_dict = {
        "district": sim_district,
        "latitude": d_prof.lat,
        "longitude": d_prof.lon,
        "fault_type": sim_fault_type,
        "weather": sim_weather,
        "infrastructure_age": float(sim_age),
        "hour_of_day": int(sim_hour),
        "team_load_pct": float(sim_load),
        "priority_level": sim_priority,
    }

    prep = artifacts["preprocessor"]
    sample_clean = prep.build_single_sample_df(sample_dict)
    sample_id3 = prep.discretize_for_id3(sample_clean)
    sample_mixed = prep.transform_mixed_dataframe(sample_clean)
    sample_norm, _ = prep.transform_numeric_matrix(sample_clean)

    sim_results: List[Dict[str, Any]] = []
    for name, clf in artifacts["classifiers"].items():
        if name.startswith("ID3"):
            pred = int(clf.predict(sample_id3)[0])
            prob = float(clf.predict_proba(sample_id3)[0, 1])
        elif name.startswith(("C4.5", "Twoing", "Gini")):
            pred = int(clf.predict(sample_mixed)[0])
            prob = float(clf.predict_proba(sample_mixed)[0, 1])
        elif name.startswith("KNN"):
            active_knn = clf if knn_use_weighted else artifacts["knn_uniform"]
            pred = int(active_knn.predict(sample_norm)[0])
            prob = float(active_knn.predict_proba(sample_norm)[0, 1])
        else:
            pred = int(clf.predict(sample_norm)[0])
            prob = float(clf.predict_proba(sample_norm)[0, 1])

        sim_results.append(
            {
                "Algoritma": name if not name.startswith("KNN") else (
                    "KNN (Sıfırdan, 1/d²)" if knn_use_weighted else "KNN (Sıfırdan, Çoğunluk)"
                ),
                "Tahmin": "SLA İhlali / Kriz (1)" if pred == 1 else "Zamanında Çözüm (0)",
                "Kriz Olasılığı (%)": round(prob * 100.0, 1),
                "pred_int": pred,
            }
        )

    sim_df = pd.DataFrame(sim_results)
    crisis_votes = int(sim_df["pred_int"].sum())
    avg_prob = float(sim_df["Kriz Olasılığı (%)"].mean())

    res_c1, res_c2 = st.columns([1.0, 1.3])
    with res_c1:
        if crisis_votes >= 4:
            st.error(
                f"**KRİTİK ALARM:** 7 algoritmadan **{crisis_votes}** tanesi SLA ihlali öngörüyor! "
                f"(Ortalama Kriz Olasılığı: **%{avg_prob:.1f}**) — Acil ek saha ekibi yönlendirilmelidir."
            )
        else:
            st.success(
                f"**KONTROL ALTINDA:** 7 algoritmadan **{7 - crisis_votes}** tanesi zamanında çözüm öngörüyor. "
                f"(Ortalama Kriz Olasılığı: **%{avg_prob:.1f}**)"
            )
        st.dataframe(sim_df[["Algoritma", "Tahmin", "Kriz Olasılığı (%)"]], width="stretch", hide_index=True)

    with res_c2:
        fig_sim = px.bar(
            sim_df.sort_values("Kriz Olasılığı (%)", ascending=True),
            x="Kriz Olasılığı (%)",
            y="Algoritma",
            orientation="h",
            color="Kriz Olasılığı (%)",
            color_continuous_scale=["#10B981", "#F59E0B", "#F43F5E"],
            range_color=[0, 100],
            text=sim_df.sort_values("Kriz Olasılığı (%)", ascending=True)["Kriz Olasılığı (%)"].map(lambda v: f"%{v:.1f}"),
            title="7 Algoritmanın Canlı Senaryo Kriz Olasılıkları (%)",
        )
        fig_sim.add_vline(x=50, line_dash="dash", line_color="#94A3B8")
        fig_sim.update_xaxes(range=[0, 105])
        fig_sim.update_coloraxes(showscale=False)
        st.plotly_chart(style_plotly(fig_sim, height=340), width="stretch")

# ===========================================================================
# TAB 3: CLUSTERING & FAULT CORRIDORS (K-MEANS + SINGLE LINKAGE)
# ===========================================================================
with tab3:
    st.markdown("### Bölüm A — K-Means (Sıfırdan) İlçe Risk Profilleme")
    km_sum = summary["kmeans_summary"]
    dist_df: pd.DataFrame = artifacts["district_profiles"]

    km_c1, km_c2 = st.columns(2)
    with km_c1:
        sse_df = pd.DataFrame(km_sum["sse_history"])
        fig_sse = px.line(
            sse_df,
            x="iteration",
            y="sse",
            markers=True,
            title=f"K-Means Yakınsama Eğrisi: İterasyon vs Toplam Kare-Hata E² (K={km_sum['n_clusters']})",
            labels={"iteration": "İterasyon", "sse": "Toplam Kare-Hata (E²)"},
        )
        fig_sse.update_traces(line=dict(color="#00D4FF", width=3), marker=dict(size=9, color="#F43F5E"))
        st.plotly_chart(style_plotly(fig_sse, height=340), width="stretch")

    with km_c2:
        elbow_df = pd.DataFrame(km_sum["elbow_curve"])
        fig_elbow = px.line(
            elbow_df,
            x="k",
            y="sse",
            markers=True,
            title="Dirsek (Elbow) Analizi: Küme Sayısı (K) vs Final E²",
            labels={"k": "Küme Sayısı (K)", "sse": "Final Toplam Kare-Hata (E²)"},
        )
        fig_elbow.update_traces(line=dict(color="#A855F7", width=3), marker=dict(size=9, color="#10B981"))
        fig_elbow.add_vline(x=km_sum["n_clusters"], line_dash="dash", line_color="#F59E0B", annotation_text="Seçilen K=4")
        st.plotly_chart(style_plotly(fig_elbow, height=340), width="stretch")

    prof_c1, prof_c2 = st.columns([1.15, 1.0])
    with prof_c1:
        fig_scatter_km = px.scatter(
            dist_df,
            x="avg_infra_age",
            y="avg_resolution_hours",
            size="fault_count",
            color="cluster_label",
            text="district",
            color_discrete_sequence=["#F43F5E", "#F59E0B", "#00D4FF", "#10B981"],
            title="İlçe Altyapı Yaşı × Ortalama Çözüm Süresi (K-Means Küme Profilleri)",
            labels={
                "avg_infra_age": "Ortalama Altyapı Yaşı (Yıl)",
                "avg_resolution_hours": "Ortalama Çözüm Süresi (Saat)",
                "cluster_label": "Risk Profili",
            },
        )
        fig_scatter_km.update_traces(textposition="top center", textfont=dict(size=10))
        st.plotly_chart(style_plotly(fig_scatter_km, height=400), width="stretch")

    with prof_c2:
        st.markdown("#### K-Means Küme Özeti (20 İlçe)")
        cluster_agg = (
            dist_df.groupby("cluster_label", as_index=False)
            .agg(
                Ilce_Sayisi=("district", "count"),
                Ort_Ariza=("fault_count", "mean"),
                Ort_Yas=("avg_infra_age", "mean"),
                Ort_Cozum_Sa=("avg_resolution_hours", "mean"),
                Kriz_Orani_Pct=("sla_breach_rate", "mean"),
            )
            .sort_values("Kriz_Orani_Pct", ascending=False)
        )
        st.dataframe(
            cluster_agg.rename(
                columns={
                    "cluster_label": "Küme Profili",
                    "Ilce_Sayisi": "İlçe",
                    "Ort_Ariza": "Ort. Arıza",
                    "Ort_Yas": "Altyapı Yaşı",
                    "Ort_Cozum_Sa": "Çözüm (sa)",
                    "Kriz_Orani_Pct": "SLA İhlal %",
                }
            ).style.format({"Ort. Arıza": "{:.1f}", "Altyapı Yaşı": "{:.1f}", "Çözüm (sa)": "{:.2f}", "SLA İhlal %": "{:.1f}%"}),
            width="stretch",
            hide_index=True,
        )
        with st.expander("Tüm 20 İlçenin Detaylı K-Means Profil Tablosu"):
            st.dataframe(
                dist_df[
                    ["district", "cluster_label", "fault_count", "avg_infra_age", "avg_resolution_hours", "sla_breach_rate", "avg_team_load"]
                ].rename(
                    columns={
                        "district": "İlçe",
                        "cluster_label": "Küme Profili",
                        "fault_count": "Arıza Sayısı",
                        "avg_infra_age": "Altyapı Yaşı",
                        "avg_resolution_hours": "Çözüm (sa)",
                        "sla_breach_rate": "SLA İhlal %",
                        "avg_team_load": "Ekip Doluluk %",
                    }
                ).sort_values("SLA İhlal %", ascending=False),
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.markdown("### Bölüm B — En Yakın Komşu / Single Linkage (Sıfırdan) Zincirleme Arıza Koridorları")
    st.caption(
        "Single Linkage, iki küme arası mesafeyi elemanlar arası minimum Öklid uzaklığı olarak hesaplar "
        "(zincirleme etkisi). Bu özelliği sayesinde dairesel olmayan, şehir hatları boyunca uzanan su/elektrik/yol arıza koridorlarını yakalar."
    )

    sl_model = artifacts["single_linkage_model"]
    corridor_df: pd.DataFrame = artifacts["corridor_sample"].copy()
    n_corridors = st.slider("Kesilecek Koridor / Küme Sayısı (K)", min_value=3, max_value=10, value=5)

    dyn_labels = sl_model.get_clusters(n_corridors)
    corridor_df["Koridor"] = [f"Koridor #{lbl + 1}" for lbl in dyn_labels]
    edges = sl_model.get_corridor_edges(n_corridors)

    # Compute exact cut height in dendrogram for the selected K
    linkage_mat = sl_model.linkage_matrix_
    cut_idx = len(linkage_mat) - n_corridors
    cut_threshold = float((linkage_mat[cut_idx, 2] + linkage_mat[min(cut_idx + 1, len(linkage_mat) - 1), 2]) / 2.0)

    sl_palette = [
        "#00D4FF", "#F43F5E", "#10B981", "#F59E0B", "#A855F7",
        "#EC4899", "#38BDF8", "#84CC16", "#FB923C", "#E879F9",
    ]

    sl_c1, sl_c2 = st.columns([1.3, 1.0])
    with sl_c1:
        fig_corr = go.Figure()
        coords_lat = corridor_df["latitude"].to_numpy()
        coords_lon = corridor_df["longitude"].to_numpy()

        # Draw minimum-distance chain links per corridor
        for c_id in range(n_corridors):
            c_edges = [e for e in edges if e[2] == c_id]
            if not c_edges:
                continue
            line_lats: List[float | None] = []
            line_lons: List[float | None] = []
            for u, v, _, _ in c_edges:
                line_lats.extend([float(coords_lat[u]), float(coords_lat[v]), None])
                line_lons.extend([float(coords_lon[u]), float(coords_lon[v]), None])
            fig_corr.add_trace(
                go.Scattermap(
                    lat=line_lats,
                    lon=line_lons,
                    mode="lines",
                    line=dict(width=2.6, color=sl_palette[c_id % len(sl_palette)]),
                    name=f"Koridor #{c_id + 1} Zinciri",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        # Overlay high-risk fault markers
        for c_id in range(n_corridors):
            sub_pts = corridor_df[dyn_labels == c_id]
            if sub_pts.empty:
                continue
            fig_corr.add_trace(
                go.Scattermap(
                    lat=sub_pts["latitude"],
                    lon=sub_pts["longitude"],
                    mode="markers",
                    marker=dict(size=8, color=sl_palette[c_id % len(sl_palette)], opacity=0.92),
                    name=f"Koridor #{c_id + 1} ({len(sub_pts)} nokta)",
                    text=sub_pts.apply(
                        lambda r: f"{r['fault_id']} | {r['district']}<br>{r['fault_type']} ({r['weather']})", axis=1
                    ),
                    hoverinfo="text",
                )
            )

        fig_corr.update_layout(
            map=dict(style="carto-darkmatter", center=dict(lat=41.00, lon=28.97), zoom=9.6),
            title=f"Single Linkage GPS Arıza Koridorları ({len(corridor_df)} Yüksek Riskli Nokta, K={n_corridors})",
            height=450,
            margin=dict(l=0, r=0, t=42, b=0),
            paper_bgcolor=DARK_PAPER_BG,
            font=dict(color="#E2E8F0"),
            legend=dict(bgcolor="rgba(15, 23, 42, 0.78)"),
        )
        st.plotly_chart(fig_corr, width="stretch")

    with sl_c2:
        fig_dend = build_plotly_dendrogram(linkage_mat, color_threshold=cut_threshold)
        st.plotly_chart(fig_dend, width="stretch")
        st.info(
            f"Seçilen **K={n_corridors}** kesiminde toplam **{len(edges)}** en yakın komşu zincir bağlantısı "
            f"aktif. En büyük arıza koridoru **{int(np.max(np.bincount(dyn_labels)))}** kritik noktayı birleştiriyor."
        )

# ===========================================================================
# TAB 4: DOMINO EFFECT ASSOCIATION RULES (APRIORI)
# ===========================================================================
with tab4:
    st.markdown("### Domino Etkisi Birliktelik Analizi (Apriori — `mlxtend`)")
    st.caption(
        "Aynı ilçe içinde 24 saatlik pencerede peş peşe meydana gelen arıza ve kriz paketlerinden (`crisis_baskets.csv`) "
        "çıkarılan zincirleme tetiklenme kuralları."
    )

    rules_all: pd.DataFrame = artifacts["apriori_rules"]
    all_unique_items = sorted(
        {item for lst in rules_all["antecedents_list"] for item in lst}
        | {item for lst in rules_all["consequents_list"] for item in lst}
    )

    ap_c1, ap_c2, ap_c3, ap_c4 = st.columns([1.0, 1.0, 1.0, 1.2])
    with ap_c1:
        min_sup = st.slider("Minimum Support", min_value=0.03, max_value=0.25, value=0.06, step=0.01)
    with ap_c2:
        min_conf = st.slider("Minimum Confidence", min_value=0.40, max_value=0.95, value=0.65, step=0.05)
    with ap_c3:
        min_lift = st.slider("Minimum Lift", min_value=1.05, max_value=5.00, value=1.80, step=0.10)
    with ap_c4:
        trigger_filter = st.selectbox("Tetikleyici Olay Filtresi", options=["Tümü"] + all_unique_items)

    filtered_rules = rules_all[
        (rules_all["support"] >= min_sup)
        & (rules_all["confidence"] >= min_conf)
        & (rules_all["lift"] >= min_lift)
    ].copy()

    if trigger_filter != "Tümü":
        filtered_rules = filtered_rules[
            filtered_rules["antecedents_list"].apply(lambda lst: trigger_filter in lst)
        ]

    rk1, rk2, rk3 = st.columns(3)
    with rk1:
        render_kpi_card("Eşleşen Domino Kuralı", f"{len(filtered_rules)}", f"Toplam havuz: {len(rules_all)} kural")
    with rk2:
        max_lift_val = f"{filtered_rules['lift'].max():.2f}x" if not filtered_rules.empty else "—"
        render_kpi_card("En Yüksek Lift", max_lift_val, "Rastlantıya göre tetiklenme gücü", "alert")
    with rk3:
        avg_conf_val = f"%{filtered_rules['confidence'].mean() * 100:.1f}" if not filtered_rules.empty else "—"
        render_kpi_card("Ortalama Güven (Confidence)", avg_conf_val, "Tetikleyici sonrası gerçekleşme", "ok")

    st.markdown("#### Filtrelenmiş Zincirleme Kriz Kuralları")
    if filtered_rules.empty:
        st.warning("Seçilen Support / Confidence / Lift eşiklerini sağlayan kural bulunamadı. Eşikleri düşürün.")
    else:
        show_rules = filtered_rules[
            ["antecedents_str", "consequents_str", "support", "confidence", "lift", "conviction"]
        ].rename(
            columns={
                "antecedents_str": "Tetikleyici Olaylar (EĞER)",
                "consequents_str": "Domino Sonucu (İSE)",
                "support": "Support",
                "confidence": "Confidence",
                "lift": "Lift",
                "conviction": "Conviction",
            }
        )
        st.dataframe(
            show_rules.style.format(
                {"Support": "{:.3f}", "Confidence": "{:.3f}", "Lift": "{:.2f}", "Conviction": "{:.2f}"}
            ),
            width="stretch",
            hide_index=True,
        )

        g_left, g_right = st.columns([1.25, 1.0])
        with g_left:
            fig_net = build_domino_network_graph(filtered_rules, top_n=18)
            st.plotly_chart(fig_net, width="stretch")

        with g_right:
            fig_bubble = px.scatter(
                filtered_rules.head(40),
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                color_continuous_scale="Turbo",
                hover_name="rule_str",
                title="Support × Confidence × Lift Dağılımı",
                labels={"support": "Support", "confidence": "Confidence", "lift": "Lift"},
            )
            st.plotly_chart(style_plotly(fig_bubble, height=470), width="stretch")

# ===========================================================================
# TAB 5: ALGORITHM LABORATORY (MATHEMATICAL DETAILS)
# ===========================================================================
with tab5:
    st.markdown("### Algoritma Laboratuvarı — 10 Algoritmanın Matematiksel Temelleri ve Rolleri")
    st.write(
        "Bu sistemde ders müfredatındaki 7 temel algoritma hiçbir makine öğrenmesi kütüphanesi kullanılmadan "
        "**saf Python + NumPy ile sıfırdan** (`src/from_scratch/`), 3 ileri düzey algoritma ise endüstri standardı "
        "kütüphanelerle (`src/models/`) geliştirilmiştir."
    )

    algo_docs = [
        (
            "1. ID3 (Iterative Dichotomiser 3)",
            "Sıfırdan (NumPy/Python)",
            "src/from_scratch/id3.py",
            "Sadece kategorik (ayrıklaştırılmış) veriler üzerinde Shannon Entropisi ve Bilgi Kazancı ile çoklu dallanan karar ağacı kurar ve okunabilir EĞER-İSE kuralları üretir.",
            r"H(T) = -\sum_{i=1}^{c} p_i \log_2(p_i), \qquad IG(T, A) = H(T) - \sum_{v \in \text{Values}(A)} \frac{|T_v|}{|T|} H(T_v)",
        ),
        (
            "2. C4.5 Karar Ağacı",
            "Sıfırdan (NumPy/Python)",
            "src/from_scratch/c45.py",
            "Sayısal ve kategorik nitelikleri birlikte işler. Sayısal sütunlarda sıralı komşu değerlerin ortalamasını aday eşik olarak dener ve en yüksek Bilgi Kazancını veren eşikten ikili böler.",
            r"t_i = \frac{v_i + v_{i+1}}{2}, \qquad B_{\text{sol}} = \{x \mid x_a \le t_i\}, \quad B_{\text{sağ}} = \{x \mid x_a > t_i\}",
        ),
        (
            "3. Twoing Algoritması",
            "Sıfırdan (NumPy/Python)",
            "src/from_scratch/twoing.py",
            "Her düğümde zorunlu ikili (sol/sağ) bölünme yapar. Tüm sayısal eşikler ve kategorik ikili alt kümeler arasında uygunluk ölçüsü Φ değerini maksimize eden bölünmeyi seçer.",
            r"\Phi(B \mid d) = 2 \cdot \frac{|B_{\text{sol}}|}{|T|} \cdot \frac{|B_{\text{sağ}}|}{|T|} \cdot \sum_{j=1}^{c} \left| P(C_j \mid B_{\text{sol}}) - P(C_j \mid B_{\text{sağ}}) \right|",
        ),
        (
            "4. Gini / CART (Classification and Regression Trees)",
            "Sıfırdan (NumPy/Python)",
            "src/from_scratch/gini_cart.py",
            "Her düğümde zorunlu ikili bölünme yapar. Ağırlıklı Gini kirliliğini en düşük (0'a en yakın) yapan sayısal eşiği veya kategorik alt küme bölümlemesini seçer.",
            r"\text{Gini}(T) = 1 - \sum_{i=1}^{c} p_i^2, \qquad \text{Gini}_{\text{split}}(T, B) = \frac{|B_{\text{sol}}|}{|T|}\text{Gini}(B_{\text{sol}}) + \frac{|B_{\text{sağ}}|}{|T|}\text{Gini}(B_{\text{sağ}})",
        ),
        (
            "5. K-En Yakın Komşu (KNN)",
            "Sıfırdan (NumPy/Python)",
            "src/from_scratch/knn.py",
            "Min-Max normalize [0, 1] özellik uzayında Öklid uzaklığı ile en yakın K arıza kaydını bulur. Standart çoğunluk oylaması ve uzaklık-ağırlıklı (1/d²) oylama modlarını destekler.",
            r"X_{\text{norm}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}}, \qquad d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{j=1}^{m} (x_j - y_j)^2}, \qquad w_i = \frac{1}{d_i^2}",
        ),
        (
            "6. Random Forest",
            "Kütüphane (scikit-learn)",
            "src/models/ensemble_models.py",
            "Bootstrap örnekleme ve rastgele özellik alt kümeleriyle yüzlerce karar ağacını birleştirerek varyansı düşürür ve SLA ihlali üzerinde özellik önem sıralaması çıkarır.",
            r"\hat{y}(\mathbf{x}) = \text{mode}\left\{ h_b(\mathbf{x}) \right\}_{b=1}^{B}, \qquad \hat{P}(y=1 \mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} P_b(y=1 \mid \mathbf{x})",
        ),
        (
            "7. XGBoost (Extreme Gradient Boosting)",
            "Kütüphane (xgboost)",
            "src/models/ensemble_models.py",
            "Önceki ağaçların artık (residual) hatalarını ikinci dereceden gradyan (Hessian) ve L2 düzenlileştirme ile ardışık olarak minimize eden yüksek performanslı boosting modelidir.",
            r"\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\left(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \frac{1}{2}\lambda \|w\|^2",
        ),
        (
            "8. K-Means Kümeleme",
            "Sıfırdan (NumPy/Python)",
            "src/from_scratch/kmeans.py",
            "20 İstanbul ilçesini arıza yoğunluğu, altyapı yaşı, çözüm süresi ve ekip doluluğuna göre K risk profiline ayırır; her iterasyonda merkezleri ve E² hatasını kaydeder.",
            r"E^2 = \sum_{k=1}^{K} \sum_{\mathbf{x} \in C_k} \|\mathbf{x} - \boldsymbol{\mu}_k\|_2^2, \qquad \boldsymbol{\mu}_k^{(t+1)} = \frac{1}{|C_k^{(t)}|} \sum_{\mathbf{x} \in C_k^{(t)}} \mathbf{x}",
        ),
        (
            "9. En Yakın Komşu / Single Linkage Hiyerarşik Kümeleme",
            "Sıfırdan (NumPy/Python)",
            "src/from_scratch/single_linkage.py",
            "Yüksek riskli GPS koordinatlarına uygulanarak şehir boyunca su/elektrik/yol hatları üstünde zincirleme yayılan arıza koridorlarını minimum elemanlar arası uzaklıkla yakalar.",
            r"d(C_a, C_b) = \min_{\mathbf{x} \in C_a,\, \mathbf{y} \in C_b} \|\mathbf{x} - \mathbf{y}\|_2, \qquad d(C_a \cup C_b, C_k) = \min\big(d(C_a, C_k),\, d(C_b, C_k)\big)",
        ),
        (
            "10. Apriori Birliktelik Analizi",
            "Kütüphane (mlxtend)",
            "src/models/apriori_engine.py",
            "24 saatlik ilçe kriz sepetlerinden (crisis_baskets.csv) sık öğe kümelerini ve zincirleme domino kurallarını Support, Confidence ve Lift metrikleriyle çıkarır.",
            r"\text{Support}(A \Rightarrow B) = P(A \cup B), \quad \text{Confidence}(A \Rightarrow B) = \frac{P(A \cup B)}{P(A)}, \quad \text{Lift}(A \Rightarrow B) = \frac{P(A \cup B)}{P(A) P(B)}",
        ),
    ]

    for title, badge, filepath, desc, latex_eq in algo_docs:
        badge_cls = "badge-scratch" if "Sıfırdan" in badge else "badge-lib"
        st.markdown(
            f"""
            <div class="algo-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <strong style="font-size:1.05rem; color:#F8FAFC;">{title}</strong>
                    <div>
                        <span class="{badge_cls}">{badge}</span>
                        <code style="margin-left:8px; color:#94A3B8; font-size:0.8rem;">{filepath}</code>
                    </div>
                </div>
                <p style="margin-top:0.55rem; margin-bottom:0.2rem; color:#CBD5E1; font-size:0.92rem;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(latex_eq)
