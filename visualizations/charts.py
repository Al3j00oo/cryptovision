"""
CryptoVision - Dashboard de visualizaciones (Matplotlib + Seaborn)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from pathlib import Path

# ── Paleta y estilo ──────────────────────────────────────────────────────────
DARK_BG   = "#0D0F14"
CARD_BG   = "#13161F"
ACCENT    = "#00F5C4"   # verde neón
ACCENT2   = "#7B5CFA"   # violeta
ACCENT3   = "#FF6B6B"   # rojo coral
GOLD      = "#FFD166"
TEXT      = "#E8EAF0"
MUTED     = "#5A5F75"

COIN_COLORS = {
    "BTC": "#F7931A",
    "ETH": "#7B5CFA",
    "SOL": "#00F5C4",
    "BNB": "#F0B90B",
    "ADA": "#0033AD",
}

def _apply_style():
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor":   CARD_BG,
        "axes.edgecolor":   MUTED,
        "axes.labelcolor":  TEXT,
        "text.color":       TEXT,
        "xtick.color":      MUTED,
        "ytick.color":      MUTED,
        "grid.color":       "#1E2130",
        "grid.linewidth":   0.6,
        "font.family":      "DejaVu Sans",
        "legend.facecolor": CARD_BG,
        "legend.edgecolor": MUTED,
    })


# ── Figura 1: Dashboard principal ────────────────────────────────────────────
def plot_main_dashboard(df: pd.DataFrame, regime_df: pd.DataFrame,
                        importances: pd.Series, out_dir: Path):
    _apply_style()
    fig = plt.figure(figsize=(22, 14), facecolor=DARK_BG)
    fig.suptitle("CryptoVision  ·  Market Intelligence Dashboard",
                 fontsize=22, fontweight="bold", color=ACCENT,
                 x=0.05, ha="left", y=0.98)
    
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.4,
                           left=0.05, right=0.97, top=0.93, bottom=0.06)

    # ── Panel 1: Precio normalizado de todas las monedas ──
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_title("Rendimiento Relativo (base 100)", color=TEXT, fontsize=11, pad=8)
    for coin, grp in df.groupby("coin"):
        g = grp.sort_values("date")
        normalized = g["close"] / g["close"].iloc[0] * 100
        ax1.plot(g["date"], normalized, label=coin,
                 color=COIN_COLORS[coin], linewidth=1.8, alpha=0.9)
    ax1.axhline(100, color=MUTED, linewidth=0.8, linestyle="--")
    ax1.legend(fontsize=8, loc="upper left", framealpha=0.3)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel("")

    # ── Panel 2: Correlación entre monedas ──
    ax2 = fig.add_subplot(gs[0, 2:])
    pivot_ret = df.pivot_table(index="date", columns="coin", values="return_1d")
    corr = pivot_ret.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    
    cmap = LinearSegmentedColormap.from_list("cv", [ACCENT3, DARK_BG, ACCENT])
    sns.heatmap(corr, ax=ax2, cmap=cmap, annot=True, fmt=".2f",
                linewidths=0.5, linecolor=DARK_BG,
                cbar_kws={"shrink": 0.8}, annot_kws={"size": 9})
    ax2.set_title("Correlación de Retornos Diarios", color=TEXT, fontsize=11, pad=8)
    ax2.tick_params(colors=TEXT)

    # ── Panel 3: RSI de BTC con zonas ──
    ax3 = fig.add_subplot(gs[1, :2])
    btc = df[df["coin"] == "BTC"].sort_values("date").dropna(subset=["rsi"])
    ax3.fill_between(btc["date"], btc["rsi"], 70, where=btc["rsi"] > 70,
                     color=ACCENT3, alpha=0.3, label="Sobrecomprado")
    ax3.fill_between(btc["date"], btc["rsi"], 30, where=btc["rsi"] < 30,
                     color=ACCENT, alpha=0.3, label="Sobrevendido")
    ax3.plot(btc["date"], btc["rsi"], color=GOLD, linewidth=1.5, label="RSI-14")
    ax3.axhline(70, color=ACCENT3, linewidth=0.8, linestyle="--", alpha=0.6)
    ax3.axhline(30, color=ACCENT, linewidth=0.8, linestyle="--", alpha=0.6)
    ax3.set_ylim(0, 100)
    ax3.set_title("BTC · RSI 14 días", color=TEXT, fontsize=11, pad=8)
    ax3.legend(fontsize=8, framealpha=0.3)
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Volatilidad anualizada por moneda ──
    ax4 = fig.add_subplot(gs[1, 2:])
    vol_data = df.groupby("coin")["volatility_14d"].mean().sort_values(ascending=False)
    bars = ax4.barh(vol_data.index, vol_data.values * 100,
                    color=[COIN_COLORS[c] for c in vol_data.index],
                    edgecolor=DARK_BG, height=0.6)
    for bar, val in zip(bars, vol_data.values * 100):
        ax4.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontsize=9, color=TEXT)
    ax4.set_title("Volatilidad Anualizada Promedio (%)", color=TEXT, fontsize=11, pad=8)
    ax4.set_xlabel("Volatilidad (%)", color=MUTED)
    ax4.grid(True, alpha=0.3, axis="x")

    # ── Panel 5: Régimen de mercado (timeline) ──
    ax5 = fig.add_subplot(gs[2, :2])
    regime_colors = {"Bull Rally": ACCENT, "Bear Crash": ACCENT3,
                     "Sideways": GOLD, "High Volatility": ACCENT2}
    
    regime_df_s = regime_df.sort_values("date")
    for _, row in regime_df_s.iterrows():
        ax5.axvspan(row["date"], row["date"] + pd.Timedelta(days=1),
                    alpha=0.4, color=regime_colors.get(row["regime_name"], MUTED),
                    linewidth=0)
    
    # Overlay BTC price
    btc_full = df[df["coin"] == "BTC"].sort_values("date")
    ax5b = ax5.twinx()
    ax5b.plot(btc_full["date"], btc_full["close"], color="white",
              linewidth=1.2, alpha=0.7, zorder=5)
    ax5b.set_ylabel("BTC USD", color=MUTED, fontsize=8)
    ax5b.tick_params(colors=MUTED)
    
    patches = [mpatches.Patch(color=v, label=k, alpha=0.8)
               for k, v in regime_colors.items()]
    ax5.legend(handles=patches, fontsize=7, loc="upper left", framealpha=0.3, ncol=2)
    ax5.set_title("Regímenes de Mercado  ·  BTC Overlay", color=TEXT, fontsize=11, pad=8)
    ax5.set_yticks([])
    ax5.grid(False)

    # ── Panel 6: Importancia de features ──
    ax6 = fig.add_subplot(gs[2, 2:])
    top_n = importances.head(9)
    y_pos = range(len(top_n))
    bars2 = ax6.barh(list(y_pos), top_n.values,
                     color=[ACCENT2] * 3 + [ACCENT] * 3 + [GOLD] * 3,
                     edgecolor=DARK_BG, height=0.6)
    ax6.set_yticks(list(y_pos))
    ax6.set_yticklabels(top_n.index, fontsize=9)
    for bar, val in zip(bars2, top_n.values):
        ax6.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=8, color=TEXT)
    ax6.set_title("Importancia de Features · Modelo Señal", color=TEXT, fontsize=11, pad=8)
    ax6.set_xlabel("Importancia (Gini)", color=MUTED)
    ax6.grid(True, alpha=0.3, axis="x")

    out_path = out_dir / "01_main_dashboard.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  ✓ Dashboard principal → {out_path.name}")
    return out_path


# ── Figura 2: BTC deep-dive (candlestick simplificado + MACD + Bollinger) ────
def plot_btc_deepdive(df: pd.DataFrame, predictions: pd.DataFrame, out_dir: Path):
    _apply_style()
    btc = df[df["coin"] == "BTC"].sort_values("date").tail(90).copy()

    fig, axes = plt.subplots(3, 1, figsize=(18, 12), facecolor=DARK_BG,
                             gridspec_kw={"height_ratios": [3, 1.2, 1.2]})
    fig.suptitle("BTC · Análisis Técnico Profundo  (últimos 90 días)",
                 fontsize=16, fontweight="bold", color=ACCENT, x=0.04, ha="left")

    # Subgráfico 1: precio + Bollinger + SMA
    ax = axes[0]
    ax.fill_between(btc["date"], btc["bb_lower"], btc["bb_upper"],
                    color=ACCENT2, alpha=0.08, label="Bollinger Bands")
    ax.plot(btc["date"], btc["bb_upper"], color=ACCENT2, linewidth=0.8, linestyle="--", alpha=0.5)
    ax.plot(btc["date"], btc["bb_lower"], color=ACCENT2, linewidth=0.8, linestyle="--", alpha=0.5)
    ax.plot(btc["date"], btc["sma_7"],  color=GOLD,    linewidth=1.2, linestyle="-",  label="SMA 7")
    ax.plot(btc["date"], btc["sma_30"], color=ACCENT3, linewidth=1.2, linestyle="-",  label="SMA 30")
    ax.plot(btc["date"], btc["close"],  color="white",  linewidth=2.0, label="Precio Cierre")

    # Predicciones (últimos puntos del set de prueba que caen en este rango)
    pred_in_range = predictions[predictions["date"].isin(btc["date"])]
    if not pred_in_range.empty:
        ax.plot(pred_in_range["date"], pred_in_range["predicted"],
                color=ACCENT, linewidth=1.8, linestyle=":", label="Predicción ML", zorder=6)

    ax.legend(fontsize=9, framealpha=0.3, loc="upper left")
    ax.set_title("")
    ax.grid(True, alpha=0.3)
    ax.set_ylabel("USD", color=MUTED)

    # Subgráfico 2: MACD
    ax2 = axes[1]
    ax2.set_facecolor(CARD_BG)
    macd_hist = btc["macd"] - btc["macd_signal"]
    colors_hist = [ACCENT if v >= 0 else ACCENT3 for v in macd_hist]
    ax2.bar(btc["date"], macd_hist, color=colors_hist, alpha=0.7, width=0.8)
    ax2.plot(btc["date"], btc["macd"],        color=GOLD,   linewidth=1.4, label="MACD")
    ax2.plot(btc["date"], btc["macd_signal"], color=ACCENT3, linewidth=1.2, label="Señal")
    ax2.axhline(0, color=MUTED, linewidth=0.8)
    ax2.legend(fontsize=8, framealpha=0.3, loc="upper left")
    ax2.set_title("MACD", color=MUTED, fontsize=9, loc="right")
    ax2.grid(True, alpha=0.3)

    # Subgráfico 3: Volumen
    ax3 = axes[2]
    ax3.set_facecolor(CARD_BG)
    vol_colors = [ACCENT if c >= o else ACCENT3
                  for c, o in zip(btc["close"], btc["open"])]
    ax3.bar(btc["date"], btc["volume"], color=vol_colors, alpha=0.75, width=0.8)
    ax3.set_title("Volumen", color=MUTED, fontsize=9, loc="right")
    ax3.set_ylabel("Vol.", color=MUTED, fontsize=8)
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
    ax3.grid(True, alpha=0.3)

    for ax_ in axes:
        ax_.tick_params(colors=MUTED)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / "02_btc_deepdive.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  ✓ BTC deep-dive     → {out_path.name}")
    return out_path


# ── Figura 3: Portfolio heatmap + distribución de retornos ───────────────────
def plot_portfolio_analysis(df: pd.DataFrame, out_dir: Path):
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=DARK_BG)
    fig.suptitle("CryptoVision  ·  Análisis de Portfolio",
                 fontsize=15, fontweight="bold", color=ACCENT, x=0.04, ha="left")

    # Panel 1: Retornos mensuales heatmap por moneda
    ax1 = axes[0]
    btc_data = df[df["coin"] == "BTC"].sort_values("date").copy()
    btc_data["month"] = btc_data["date"].dt.to_period("M")
    monthly = btc_data.groupby("month")["return_1d"].sum().reset_index()
    monthly["year"]  = monthly["month"].dt.year
    monthly["mon"]   = monthly["month"].dt.month
    pivot_m = monthly.pivot(index="year", columns="mon", values="return_1d")
    pivot_m.columns = ["Ene","Feb","Mar","Abr","May","Jun",
                       "Jul","Ago","Sep","Oct","Nov","Dic"][:len(pivot_m.columns)]
    
    cmap2 = LinearSegmentedColormap.from_list("rv", [ACCENT3, DARK_BG, ACCENT])
    sns.heatmap(pivot_m, ax=ax1, cmap=cmap2, center=0,
                annot=True, fmt=".2f", linewidths=0.5, linecolor=DARK_BG,
                annot_kws={"size": 8},
                cbar_kws={"shrink": 0.8, "label": "Retorno acumulado"})
    ax1.set_title("BTC · Retornos Mensuales", color=TEXT, fontsize=11, pad=8)
    ax1.tick_params(colors=TEXT)

    # Panel 2: Distribución de retornos diarios (todas las monedas)
    ax2 = axes[1]
    for coin, grp in df.groupby("coin"):
        rets = grp["return_1d"].dropna()
        sns.kdeplot(rets, ax=ax2, label=coin, color=COIN_COLORS[coin],
                    linewidth=2, fill=True, alpha=0.06)
    
    ax2.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax2.set_xlim(-0.15, 0.15)
    ax2.set_title("Distribución de Retornos Diarios", color=TEXT, fontsize=11, pad=8)
    ax2.set_xlabel("Retorno Diario", color=MUTED)
    ax2.set_ylabel("Densidad", color=MUTED)
    ax2.legend(fontsize=9, framealpha=0.3)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "03_portfolio_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  ✓ Portfolio         → {out_path.name}")
    return out_path
