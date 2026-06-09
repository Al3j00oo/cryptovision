"""
CryptoVision - Generador de reporte de texto con métricas clave
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime


def generate_report(df: pd.DataFrame, clf_report: dict,
                    mape: float, regime_df: pd.DataFrame,
                    importances, out_dir: Path) -> Path:

    lines = []
    sep = "═" * 64

    lines += [
        sep,
        "  C R Y P T O V I S I O N  ·  Reporte de Análisis",
        f"  Generado: {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
        sep, "",
    ]

    # ── Resumen de datos ──
    lines += ["▌ RESUMEN DE DATOS", "-" * 40]
    lines.append(f"  Período analizado : {df['date'].min().date()} → {df['date'].max().date()}")
    lines.append(f"  Monedas           : {', '.join(sorted(df['coin'].unique()))}")
    lines.append(f"  Total registros   : {len(df):,}")
    lines.append("")

    # ── Rendimiento por moneda ──
    lines += ["▌ RENDIMIENTO PERÍODO COMPLETO", "-" * 40]
    for coin, grp in df.groupby("coin"):
        g = grp.sort_values("date")
        ret = (g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100
        vol = g["volatility_14d"].mean() * 100
        last_rsi = g["rsi"].dropna().iloc[-1]
        sign = "▲" if ret > 0 else "▼"
        lines.append(f"  {coin:<5}  {sign} {ret:+7.2f}%   Volatilidad: {vol:5.1f}%   RSI actual: {last_rsi:.1f}")
    lines.append("")

    # ── Estadísticas de retornos ──
    lines += ["▌ ESTADÍSTICAS DE RETORNOS DIARIOS", "-" * 40]
    pivot = df.pivot_table(index="date", columns="coin", values="return_1d")
    for coin in sorted(df["coin"].unique()):
        s = pivot[coin].dropna()
        lines.append(
            f"  {coin:<5}  Media: {s.mean()*100:+.3f}%  "
            f"Std: {s.std()*100:.3f}%  "
            f"Skew: {s.skew():+.2f}  "
            f"Kurt: {s.kurtosis():+.2f}"
        )
    lines.append("")

    # ── Correlaciones ──
    lines += ["▌ CORRELACIONES DE RETORNOS", "-" * 40]
    corr = pivot.corr()
    coins = sorted(df["coin"].unique())
    for i, c1 in enumerate(coins):
        for c2 in coins[i+1:]:
            lines.append(f"  {c1} ↔ {c2}  :  {corr.loc[c1, c2]:.3f}")
    lines.append("")

    # ── Modelo de clasificación ──
    lines += ["▌ MODELO ML — CLASIFICADOR DE SEÑAL (RF)", "-" * 40]
    for label in ["BUY", "HOLD", "SELL"]:
        if label in clf_report:
            m = clf_report[label]
            lines.append(
                f"  {label:<5}  Precisión: {m['precision']:.3f}  "
                f"Recall: {m['recall']:.3f}  "
                f"F1: {m['f1-score']:.3f}  "
                f"Soporte: {int(m['support'])}"
            )
    acc = clf_report.get("accuracy", 0)
    lines.append(f"  Accuracy global: {acc:.3f}")
    lines.append("")

    # ── Modelo de regresión ──
    lines += ["▌ MODELO ML — PREDICCIÓN DE PRECIO BTC (GBR)", "-" * 40]
    lines.append(f"  MAPE (error porcentual absoluto): {mape*100:.2f}%")
    lines.append(f"  Precisión estimada del modelo  : {(1-mape)*100:.2f}%")
    lines.append("")

    # ── Features más importantes ──
    lines += ["▌ TOP FEATURES — SEÑAL DE TRADING", "-" * 40]
    for feat, imp in importances.head(9).items():
        bar = "█" * int(imp * 200)
        lines.append(f"  {feat:<20} {imp:.4f}  {bar}")
    lines.append("")

    # ── Régimen actual ──
    lines += ["▌ RÉGIMEN DE MERCADO DETECTADO", "-" * 40]
    last_regime = regime_df.sort_values("date").iloc[-1]
    regime_counts = regime_df["regime_name"].value_counts()
    lines.append(f"  Régimen más reciente: {last_regime['regime_name']}")
    lines.append(f"  Fecha              : {last_regime['date'].date()}")
    lines.append("")
    lines.append("  Distribución histórica de regímenes:")
    for name, count in regime_counts.items():
        pct = count / len(regime_df) * 100
        bar = "▓" * int(pct / 3)
        lines.append(f"    {name:<18} {pct:5.1f}%  {bar}")
    lines.append("")

    lines += [sep,
              "  Disclaimer: Este análisis usa datos sintéticos.",
              "  No constituye asesoría financiera.",
              sep]

    out_path = out_dir / "cryptovision_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    print(f"  ✓ Reporte de texto  → {out_path.name}")
    return out_path
