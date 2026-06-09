"""
CryptoVision v2
═══════════════
Pipeline mejorado:
  - Datos reales via CoinGecko (fallback a sintéticos)
  - Sin data leakage (Pipeline scikit-learn)
  - Clusters semánticos por centroide
  - Modelos persistidos con joblib
  - Dashboard HTML interactivo (Chart.js)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from data.generator import generate_all_coins, compute_features
from data.coingecko import fetch_all_coins
from models.ml_engine import (
    train_signal_model,
    train_price_model,
    cluster_market_regimes,
)
from visualizations.charts import (
    plot_main_dashboard,
    plot_btc_deepdive,
    plot_portfolio_analysis,
)
from visualizations.interactive_dashboard import generate_dashboard
from reports.report_gen import generate_report


def main():
    print("\n" + "═" * 60)
    print("  CryptoVision v2  ·  Pipeline de análisis")
    print("═" * 60)

    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)

    # ── 1. Datos ──────────────────────────────────────────────
    print("\n[1/5] Obteniendo datos de mercado...")
    real_df, is_real = fetch_all_coins(days=365)

    if is_real:
        raw_df = real_df
        data_source = "real"
        print(f"      ✓ Datos reales de CoinGecko")
    else:
        print("      ⚠ Sin acceso a CoinGecko → usando datos sintéticos")
        raw_df = generate_all_coins(days=500)
        data_source = "synthetic"

    df = compute_features(raw_df)
    print(f"      {len(df):,} filas · {df['coin'].nunique()} monedas · "
          f"{df['date'].min().date()} → {df['date'].max().date()}")

    # ── 2. Modelos ML ─────────────────────────────────────────
    print("\n[2/5] Entrenando modelos ML (sin data leakage)...")
    pipeline, clf_report, importances = train_signal_model(df)
    print(f"      Clasificador   → Accuracy: {clf_report['accuracy']:.3f}  "
          f"(guardado en output/models/)")

    price_model, price_scaler, mape, predictions = train_price_model(df, coin="BTC")
    print(f"      Regresor BTC   → MAPE: {mape*100:.2f}%  "
          f"(guardado en output/models/)")

    regime_df, km, reg_scaler = cluster_market_regimes(df)
    last = regime_df.sort_values("date").iloc[-1]["regime_name"]
    print(f"      Clustering     → Régimen actual: {last}  "
          f"(guardado en output/models/)")

    # ── 3. CSVs ───────────────────────────────────────────────
    print("\n[3/5] Guardando datos procesados...")
    df.to_csv(out_dir / "market_data_features.csv", index=False)
    regime_df.to_csv(out_dir / "market_regimes.csv", index=False)
    predictions.to_csv(out_dir / "btc_price_predictions.csv", index=False)
    print(f"      CSV → {out_dir}/")

    # ── 4. Visualizaciones ────────────────────────────────────
    print("\n[4/5] Generando visualizaciones...")
    img_dir = out_dir / "charts"
    img_dir.mkdir(exist_ok=True)

    plot_main_dashboard(df, regime_df, importances, img_dir)
    plot_btc_deepdive(df, predictions, img_dir)
    plot_portfolio_analysis(df, img_dir)

    generate_dashboard(df, regime_df, predictions, importances,
                       clf_report, mape, data_source, out_dir)

    # ── 5. Reporte ────────────────────────────────────────────
    print("\n[5/5] Generando reporte...")
    generate_report(df, clf_report, mape, regime_df, importances, out_dir)

    print("\n" + "═" * 60)
    print("  ✅  Pipeline v2 completado")
    print(f"  📁  Resultados en: {out_dir.resolve()}")
    print("      ├─ dashboard.html           ← ABRE ESTO en tu navegador")
    print("      ├─ market_data_features.csv")
    print("      ├─ market_regimes.csv")
    print("      ├─ btc_price_predictions.csv")
    print("      ├─ cryptovision_report.txt")
    print("      ├─ models/")
    print("      │    ├─ signal_classifier.joblib")
    print("      │    ├─ price_regressor_btc.joblib")
    print("      │    └─ regime_clustering.joblib")
    print("      └─ charts/")
    print("           ├─ 01_main_dashboard.png")
    print("           ├─ 02_btc_deepdive.png")
    print("           └─ 03_portfolio_analysis.png")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
