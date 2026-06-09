"""
CryptoVision - Dashboard interactivo HTML/JS (sin dependencia de Plotly)
Genera un archivo HTML standalone con charts interactivos usando Chart.js embebido.
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path


COIN_COLORS = {
    "BTC": "#F7931A", "ETH": "#7B5CFA",
    "SOL": "#00F5C4", "BNB": "#F0B90B", "ADA": "#4D9EFF",
}
REGIME_COLORS = {
    "Bull Rally": "#00C896", "Bear Crash": "#FF5B5B",
    "Sideways": "#FFD166", "High Volatility": "#A78BFA",
}


def _to_js(val):
    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return "null"
    return json.dumps(val)


def _series_to_js(series: pd.Series) -> str:
    vals = [None if (isinstance(v, float) and (np.isnan(v) or np.isinf(v))) else round(float(v), 6)
            for v in series]
    return json.dumps(vals)


def _dates_to_js(series: pd.Series) -> str:
    return json.dumps([str(d)[:10] for d in series])


def generate_dashboard(df: pd.DataFrame, regime_df: pd.DataFrame,
                       predictions: pd.DataFrame, importances: pd.Series,
                       clf_report: dict, mape: float,
                       data_source: str, out_dir: Path) -> Path:

    coins = sorted(df["coin"].unique())
    btc = df[df["coin"] == "BTC"].sort_values("date").dropna(subset=["rsi", "macd", "close"])

    # ── Datos para gráficas ──────────────────────────────────────────────────
    # 1. Rendimiento relativo
    perf_datasets = []
    for coin in coins:
        g = df[df["coin"] == coin].sort_values("date")
        norm = (g["close"] / g["close"].iloc[0] * 100).round(2)
        perf_datasets.append({
            "label": coin, "data": norm.tolist(),
            "borderColor": COIN_COLORS[coin], "backgroundColor": "transparent",
            "borderWidth": 2, "pointRadius": 0, "tension": 0.3,
        })

    dates_all = btc["date"].dt.strftime("%Y-%m-%d").tolist()

    # 2. BTC precio + predicciones
    btc_close = btc["close"].round(2).tolist()
    pred_aligned = predictions.copy()
    pred_aligned["date_str"] = pd.to_datetime(pred_aligned["date"]).dt.strftime("%Y-%m-%d")
    btc_dates_str = btc["date"].dt.strftime("%Y-%m-%d").tolist()
    pred_map = dict(zip(pred_aligned["date_str"], pred_aligned["predicted"].round(2)))
    btc_pred = [pred_map.get(d) for d in btc_dates_str]

    # 3. RSI
    btc_rsi = [round(v, 2) if not np.isnan(v) else None for v in btc["rsi"]]

    # 4. MACD
    btc_macd = [round(v, 4) if not np.isnan(v) else None for v in btc["macd"]]
    btc_macd_sig = [round(v, 4) if not np.isnan(v) else None for v in btc["macd_signal"]]
    btc_macd_hist = [
        round(float(m - s), 4) if (m is not None and s is not None) else None
        for m, s in zip(btc_macd, btc_macd_sig)
    ]

    # 5. Volatilidad por moneda
    vol_labels = []
    vol_values = []
    vol_colors = []
    for coin in coins:
        g = df[df["coin"] == coin].dropna(subset=["volatility_14d"])
        vol_labels.append(coin)
        vol_values.append(round(g["volatility_14d"].mean() * 100, 2))
        vol_colors.append(COIN_COLORS[coin])

    # 6. Correlación (heatmap simplificado con retornos)
    pivot = df.pivot_table(index="date", columns="coin", values="return_1d").dropna(how="any")
    corr = pivot.corr()
    corr_coins = list(corr.columns)
    corr_data = []
    for i, c1 in enumerate(corr_coins):
        for j, c2 in enumerate(corr_coins):
            corr_data.append({"x": c2, "y": c1, "v": round(corr.loc[c1, c2], 3)})

    # 7. Retornos por moneda (boxplot simplificado como scatter)
    ret_datasets = []
    for coin in coins:
        g = df[df["coin"] == coin].dropna(subset=["return_1d"])
        sample = g["return_1d"].sample(min(120, len(g)), random_state=42)
        ret_datasets.append({
            "label": coin,
            "data": [{"x": coin, "y": round(v * 100, 3)} for v in sample],
            "backgroundColor": COIN_COLORS[coin] + "88",
            "borderColor": COIN_COLORS[coin],
            "borderWidth": 1, "pointRadius": 3,
        })

    # 8. Feature importances
    fi_labels = importances.index.tolist()
    fi_values = [round(v, 4) for v in importances.values]
    fi_colors = ["#7B5CFA"] * 3 + ["#00C896"] * 3 + ["#FFD166"] * 3

    # 9. Regímenes timeline (condensado: contar días por régimen por mes)
    regime_df2 = regime_df.copy()
    regime_df2["month"] = pd.to_datetime(regime_df2["date"]).dt.to_period("M").astype(str)
    regime_counts = regime_df2.groupby(["month", "regime_name"]).size().unstack(fill_value=0)
    regime_months = regime_counts.index.tolist()
    regime_series = []
    for rname, color in REGIME_COLORS.items():
        if rname in regime_counts.columns:
            regime_series.append({
                "label": rname,
                "data": regime_counts[rname].tolist(),
                "backgroundColor": color + "CC",
                "borderColor": color,
                "borderWidth": 1,
            })

    # 10. Métricas del clasificador
    clf_metrics = []
    for label in ["BUY", "HOLD", "SELL"]:
        if label in clf_report:
            m = clf_report[label]
            clf_metrics.append({
                "label": label,
                "precision": round(m["precision"], 3),
                "recall": round(m["recall"], 3),
                "f1": round(m["f1-score"], 3),
            })
    accuracy = round(clf_report.get("accuracy", 0) * 100, 1)
    mape_pct  = round(mape * 100, 2)
    last_regime = regime_df.sort_values("date").iloc[-1]["regime_name"]
    last_regime_color = REGIME_COLORS.get(last_regime, "#888")

    # Retorno 30d por moneda
    summaries = []
    for coin in coins:
        g = df[df["coin"] == coin].sort_values("date")
        ret30 = round((g["close"].iloc[-1] / g["close"].iloc[-30] - 1) * 100, 2) if len(g) >= 30 else 0
        rsi_last = round(g["rsi"].dropna().iloc[-1], 1)
        signal_color = "#00C896" if ret30 > 0 else "#FF5B5B"
        summaries.append({
            "coin": coin, "ret30": ret30, "rsi": rsi_last,
            "color": COIN_COLORS[coin], "signal_color": signal_color,
        })

    # ── Construcción del HTML ────────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CryptoVision · Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{background:#0D0F14;color:#E8EAF0;font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh}}
  header{{background:#0A0C10;border-bottom:1px solid #1E2130;padding:18px 32px;display:flex;align-items:center;justify-content:space-between}}
  header h1{{font-size:20px;font-weight:700;color:#00F5C4;letter-spacing:.04em}}
  header .sub{{font-size:12px;color:#5A5F75;margin-top:3px}}
  .badge{{font-size:11px;padding:4px 10px;border-radius:20px;font-weight:600}}
  .badge-real{{background:#00C89622;color:#00C896;border:1px solid #00C89644}}
  .badge-synth{{background:#FFD16622;color:#FFD166;border:1px solid #FFD16644}}
  main{{padding:24px 32px;max-width:1400px;margin:0 auto}}
  .kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:24px}}
  .kpi{{background:#13161F;border:1px solid #1E2130;border-radius:10px;padding:14px 16px}}
  .kpi .label{{font-size:11px;color:#5A5F75;text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px}}
  .kpi .value{{font-size:22px;font-weight:700}}
  .kpi .sub2{{font-size:11px;color:#5A5F75;margin-top:3px}}
  .grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
  .grid-3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin-bottom:16px}}
  .card{{background:#13161F;border:1px solid #1E2130;border-radius:10px;padding:18px}}
  .card h3{{font-size:12px;color:#5A5F75;text-transform:uppercase;letter-spacing:.06em;margin-bottom:14px;font-weight:500}}
  .chart-wrap{{position:relative;width:100%}}
  .coin-row{{display:flex;align-items:center;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1E2130}}
  .coin-row:last-child{{border-bottom:none}}
  .coin-dot{{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:8px}}
  .metric-table{{width:100%;font-size:12px;border-collapse:collapse}}
  .metric-table th{{color:#5A5F75;font-weight:500;text-align:left;padding:5px 8px;border-bottom:1px solid #1E2130}}
  .metric-table td{{padding:6px 8px;border-bottom:1px solid #0D0F14}}
  .tab-bar{{display:flex;gap:4px;margin-bottom:14px}}
  .tab{{background:transparent;border:1px solid #1E2130;color:#5A5F75;padding:5px 14px;border-radius:6px;cursor:pointer;font-size:12px;transition:.15s}}
  .tab.active{{background:#1E2130;color:#E8EAF0;border-color:#2E3350}}
  @media(max-width:900px){{.grid-2,.grid-3{{grid-template-columns:1fr}}}}
  .full-width{{margin-bottom:16px}}
</style>
</head>
<body>
<header>
  <div>
    <h1>CryptoVision</h1>
    <div class="sub">Market Intelligence Dashboard</div>
  </div>
  <span class="badge {'badge-real' if data_source == 'real' else 'badge-synth'}">
    {'📡 Datos reales (CoinGecko)' if data_source == 'real' else '🧪 Datos sintéticos'}
  </span>
</header>
<main>

  <!-- KPIs -->
  <div class="kpi-grid">
    {''.join(f"""
    <div class="kpi">
      <div class="label"><span class="coin-dot" style="background:{s['color']}"></span>{s['coin']}</div>
      <div class="value" style="color:{s['signal_color']}">{'+' if s['ret30']>0 else ''}{s['ret30']}%</div>
      <div class="sub2">30 días · RSI {s['rsi']}</div>
    </div>""" for s in summaries)}
    <div class="kpi">
      <div class="label">Accuracy señal</div>
      <div class="value" style="color:#7B5CFA">{accuracy}%</div>
      <div class="sub2">Random Forest</div>
    </div>
    <div class="kpi">
      <div class="label">MAPE precio BTC</div>
      <div class="value" style="color:#FFD166">{mape_pct}%</div>
      <div class="sub2">Gradient Boosting</div>
    </div>
    <div class="kpi">
      <div class="label">Régimen actual</div>
      <div class="value" style="font-size:14px;color:{last_regime_color}">{last_regime}</div>
      <div class="sub2">KMeans clustering</div>
    </div>
  </div>

  <!-- Fila 1 -->
  <div class="grid-2">
    <div class="card">
      <h3>Rendimiento relativo (base 100)</h3>
      <div class="chart-wrap" style="height:240px"><canvas id="perfChart" role="img" aria-label="Rendimiento relativo de 5 criptomonedas"></canvas></div>
    </div>
    <div class="card">
      <h3>BTC · Precio cierre + predicción ML</h3>
      <div class="chart-wrap" style="height:240px"><canvas id="priceChart" role="img" aria-label="Precio BTC y predicción ML"></canvas></div>
    </div>
  </div>

  <!-- Fila 2 -->
  <div class="grid-3">
    <div class="card">
      <h3>RSI 14 días · BTC</h3>
      <div class="chart-wrap" style="height:180px"><canvas id="rsiChart" role="img" aria-label="RSI de BTC"></canvas></div>
    </div>
    <div class="card">
      <h3>MACD · BTC</h3>
      <div class="chart-wrap" style="height:180px"><canvas id="macdChart" role="img" aria-label="MACD de BTC"></canvas></div>
    </div>
    <div class="card">
      <h3>Volatilidad anualizada</h3>
      <div class="chart-wrap" style="height:180px"><canvas id="volChart" role="img" aria-label="Volatilidad por moneda"></canvas></div>
    </div>
  </div>

  <!-- Fila 3 -->
  <div class="grid-2">
    <div class="card">
      <h3>Regímenes de mercado por mes</h3>
      <div class="chart-wrap" style="height:220px"><canvas id="regimeChart" role="img" aria-label="Distribución de regímenes de mercado"></canvas></div>
    </div>
    <div class="card">
      <h3>Distribución retornos diarios (%)</h3>
      <div class="chart-wrap" style="height:220px"><canvas id="retChart" role="img" aria-label="Distribución de retornos diarios"></canvas></div>
    </div>
  </div>

  <!-- Fila 4 -->
  <div class="grid-2">
    <div class="card">
      <h3>Importancia de features · Clasificador</h3>
      <div class="chart-wrap" style="height:220px"><canvas id="fiChart" role="img" aria-label="Importancia de features en el clasificador"></canvas"></div>
    </div>
    <div class="card">
      <h3>Métricas del clasificador por clase</h3>
      <table class="metric-table">
        <tr><th>Clase</th><th>Precisión</th><th>Recall</th><th>F1</th></tr>
        {''.join(f"<tr><td>{m['label']}</td><td>{m['precision']}</td><td>{m['recall']}</td><td>{m['f1']}</td></tr>" for m in clf_metrics)}
        <tr style="font-weight:700"><td colspan="2">Accuracy global</td><td colspan="2" style="color:#7B5CFA">{accuracy}%</td></tr>
      </table>
    </div>
  </div>

</main>

<script>
const DATES = {json.dumps(dates_all)};
const PERF_DS = {json.dumps(perf_datasets)};
const BTC_CLOSE = {json.dumps(btc_close)};
const BTC_PRED  = {json.dumps(btc_pred)};
const BTC_RSI   = {json.dumps(btc_rsi)};
const BTC_MACD  = {json.dumps(btc_macd)};
const BTC_MACD_SIG = {json.dumps(btc_macd_sig)};
const BTC_MACD_HIST = {json.dumps(btc_macd_hist)};
const VOL_LABELS = {json.dumps(vol_labels)};
const VOL_VALUES = {json.dumps(vol_values)};
const VOL_COLORS = {json.dumps(vol_colors)};
const FI_LABELS  = {json.dumps(fi_labels)};
const FI_VALUES  = {json.dumps(fi_values)};
const FI_COLORS  = {json.dumps(fi_colors)};
const REGIME_MONTHS = {json.dumps(regime_months)};
const REGIME_SERIES = {json.dumps(regime_series)};
const RET_DS = {json.dumps(ret_datasets)};

const GRID_COLOR = '#1E2130';
const TEXT_COLOR = '#5A5F75';
const base = {{
  responsive:true, maintainAspectRatio:false,
  plugins:{{legend:{{display:false}}}},
  scales:{{
    x:{{ticks:{{color:TEXT_COLOR,maxRotation:0,autoSkip:true,maxTicksLimit:8}},grid:{{color:GRID_COLOR}}}},
    y:{{ticks:{{color:TEXT_COLOR}},grid:{{color:GRID_COLOR}}}}
  }}
}};

// 1. Rendimiento relativo
new Chart('perfChart', {{
  type:'line', data:{{labels:DATES, datasets:PERF_DS}},
  options:{{...base, plugins:{{legend:{{display:true,labels:{{color:'#E8EAF0',boxWidth:10,font:{{size:11}}}}}}}}}}
}});

// 2. Precio + predicción
new Chart('priceChart', {{
  type:'line',
  data:{{labels:DATES, datasets:[
    {{label:'Real',data:BTC_CLOSE,borderColor:'#E8EAF0',backgroundColor:'transparent',borderWidth:1.5,pointRadius:0,tension:0.2}},
    {{label:'ML Pred',data:BTC_PRED,borderColor:'#00F5C4',backgroundColor:'transparent',borderWidth:1.5,pointRadius:0,tension:0.2,borderDash:[4,3]}}
  ]}},
  options:{{...base, plugins:{{legend:{{display:true,labels:{{color:'#E8EAF0',boxWidth:10,font:{{size:11}}}}}}}}}}
}});

// 3. RSI
new Chart('rsiChart', {{
  type:'line',
  data:{{labels:DATES, datasets:[
    {{label:'RSI',data:BTC_RSI,borderColor:'#FFD166',backgroundColor:'transparent',borderWidth:1.5,pointRadius:0}}
  ]}},
  options:{{...base,
    plugins:{{annotation:{{annotations:{{}}}}, legend:{{display:false}}}},
    scales:{{
      x:{{ticks:{{color:TEXT_COLOR,maxTicksLimit:6}},grid:{{color:GRID_COLOR}}}},
      y:{{min:0,max:100,ticks:{{color:TEXT_COLOR,stepSize:25}},grid:{{color:GRID_COLOR}}}}
    }}
  }}
}});

// 4. MACD
new Chart('macdChart', {{
  type:'bar',
  data:{{labels:DATES, datasets:[
    {{type:'line',label:'MACD',data:BTC_MACD,borderColor:'#FFD166',backgroundColor:'transparent',borderWidth:1.5,pointRadius:0,order:0}},
    {{type:'line',label:'Signal',data:BTC_MACD_SIG,borderColor:'#FF6B6B',backgroundColor:'transparent',borderWidth:1.2,pointRadius:0,order:1}},
    {{type:'bar',label:'Histograma',data:BTC_MACD_HIST,
      backgroundColor:BTC_MACD_HIST.map(v=>v>=0?'#00C89655':'#FF5B5B55'),
      borderColor:BTC_MACD_HIST.map(v=>v>=0?'#00C896':'#FF5B5B'),
      borderWidth:1,order:2}}
  ]}},
  options:{{...base, plugins:{{legend:{{display:false}}}}}}
}});

// 5. Volatilidad
new Chart('volChart', {{
  type:'bar',
  data:{{labels:VOL_LABELS, datasets:[{{data:VOL_VALUES,backgroundColor:VOL_COLORS,borderRadius:4}}]}},
  options:{{
    responsive:true,maintainAspectRatio:false,
    indexAxis:'y',
    plugins:{{legend:{{display:false}}}},
    scales:{{
      x:{{ticks:{{color:TEXT_COLOR,callback:v=>v+'%'}},grid:{{color:GRID_COLOR}}}},
      y:{{ticks:{{color:'#E8EAF0'}},grid:{{color:GRID_COLOR}}}}
    }}
  }}
}});

// 6. Regímenes
new Chart('regimeChart', {{
  type:'bar',
  data:{{labels:REGIME_MONTHS, datasets:REGIME_SERIES}},
  options:{{
    responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:true,labels:{{color:'#E8EAF0',boxWidth:10,font:{{size:10}}}}}}}},
    scales:{{
      x:{{stacked:true,ticks:{{color:TEXT_COLOR,maxTicksLimit:8,maxRotation:45}},grid:{{color:GRID_COLOR}}}},
      y:{{stacked:true,ticks:{{color:TEXT_COLOR}},grid:{{color:GRID_COLOR}}}}
    }}
  }}
}});

// 7. Retornos scatter
new Chart('retChart', {{
  type:'scatter',
  data:{{datasets:RET_DS}},
  options:{{
    responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:true,labels:{{color:'#E8EAF0',boxWidth:10,font:{{size:10}}}}}}}},
    scales:{{
      x:{{type:'category',labels:{json.dumps(coins)},ticks:{{color:'#E8EAF0'}},grid:{{color:GRID_COLOR}}}},
      y:{{ticks:{{color:TEXT_COLOR,callback:v=>v+'%'}},grid:{{color:GRID_COLOR}}}}
    }}
  }}
}});

// 8. Feature importances
new Chart('fiChart', {{
  type:'bar',
  data:{{labels:FI_LABELS, datasets:[{{data:FI_VALUES,backgroundColor:FI_COLORS,borderRadius:4}}]}},
  options:{{
    responsive:true,maintainAspectRatio:false,
    indexAxis:'y',
    plugins:{{legend:{{display:false}}}},
    scales:{{
      x:{{ticks:{{color:TEXT_COLOR}},grid:{{color:GRID_COLOR}}}},
      y:{{ticks:{{color:'#E8EAF0',font:{{size:11}}}},grid:{{color:GRID_COLOR}}}}
    }}
  }}
}});
</script>
</body>
</html>"""

    out_path = out_dir / "dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"  ✓ Dashboard HTML    → {out_path.name}")
    return out_path
