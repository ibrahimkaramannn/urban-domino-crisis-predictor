"""Master end-to-end execution script for the Urban Domino-Effect Crisis System.

Running `python run_pipeline.py` will:
  1. Generate deterministic municipal fault and crisis basket CSV datasets.
  2. Clean, impute, clip outliers, normalize, and discretize features.
  3. Train and benchmark all 10 mandatory data mining algorithms.
  4. Save `results/benchmark_metrics.json` and `results/model_artifacts.pkl`.
"""

from __future__ import annotations

from pathlib import Path

from src.data.generate_data import save_datasets
from src.evaluation.benchmark import run_full_benchmark


def main() -> None:
    """Execute full data generation, model training, and benchmark export."""
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    results_dir = root / "results"

    print("=" * 76)
    print("SEHIR ICI 'DOMINO ETKISI' KRIZ VE ARIZA ONGORU SISTEMI - PIPELINE")
    print("=" * 76)

    print("\n[1/3] Sentetik belediye ariza ve kriz sepeti verileri uretiliyor (seed=42)...")
    faults_path, baskets_path = save_datasets(data_dir=data_dir, seed=42)
    print(f"  -> Olusturuldu: {faults_path}")
    print(f"  -> Olusturuldu: {baskets_path}")

    print("\n[2/3] On isleme ve 10 zorunlu algoritma egitimi / benchmark calistiriliyor...")
    summary, _ = run_full_benchmark(
        faults_csv=faults_path,
        baskets_csv=baskets_path,
        results_dir=results_dir,
        seed=42,
    )

    print("\n[3/3] Benchmark Sonuclari Ozeti (Stratified %80/%20 Train/Test):")
    print("-" * 76)
    header = f"{'Algoritma':<26} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'Sure(s)':>8}"
    print(header)
    print("-" * 76)
    for row in summary["classification_benchmark"]:
        auc_str = f"{row['roc_auc']:.4f}" if row["roc_auc"] is not None else "  N/A "
        print(
            f"{row['model']:<26} "
            f"{row['accuracy']:>7.4f} "
            f"{row['precision']:>7.4f} "
            f"{row['recall']:>7.4f} "
            f"{row['f1_score']:>7.4f} "
            f"{auc_str:>7} "
            f"{row['train_time_sec']:>8.4f}"
        )
    print("-" * 76)

    km = summary["kmeans_summary"]
    sl = summary["single_linkage_summary"]
    ap = summary["apriori_summary"]
    print(
        f"K-Means (Sifirdan):       K={km['n_clusters']}, "
        f"Iterasyon={km['n_iterations']}, Final E^2={km['final_sse']:.4f} ({km['train_time_sec']:.4f}s)"
    )
    print(
        f"Single Linkage (Sifirdan): N={sl['n_points']} yuksek riskli GPS noktasi, "
        f"Koridor={sl['default_n_clusters']} ({sl['train_time_sec']:.4f}s)"
    )
    print(
        f"Apriori (mlxtend):        {ap['n_frequent_itemsets']} sik oge kumesi, "
        f"{ap['n_rules']} birliktelik kurali ({ap['train_time_sec']:.4f}s)"
    )
    print("\nCiktilar basariyla kaydedildi:")
    print(f"  -> {results_dir / 'benchmark_metrics.json'}")
    print(f"  -> {results_dir / 'model_artifacts.pkl'}")
    print("=" * 76)


if __name__ == "__main__":
    main()
