# CryptoVision 🔮

**Dashboard de Análisis de Mercado de Criptomonedas con Machine Learning**

Proyecto original con datos sintéticos realistas que combina análisis técnico,
modelos de ML y visualizaciones avanzadas en un pipeline completo.

---

## ¿Qué hace?

| Módulo | Tecnología | Descripción |
|--------|-----------|-------------|
| Generador de datos | NumPy · Pandas | GBM con ciclos de mercado y 5 monedas |
| Indicadores técnicos | Pandas | RSI, MACD, Bollinger Bands, SMA, EMA, volatilidad |
| Clasificador de señal | Scikit-learn RF | Predice BUY / HOLD / SELL a 7 días |
| Predicción de precio | Scikit-learn GBR | Regresión del precio siguiente de BTC |
| Clustering de mercado | Scikit-learn KMeans | Bull Rally / Bear Crash / Sideways / High Volatility |
| Dashboard visual | Matplotlib · Seaborn | 3 figuras con 8 paneles temáticos |
| Reporte de texto | Python | Métricas, correlaciones, importancias y régimen actual |

---

## Instalación y uso

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar pipeline completo
python main.py
```

## Salidas generadas (`output/`)

```
output/
├── market_data_features.csv        ← Datos con todos los indicadores
├── market_regimes.csv              ← Régimen diario detectado
├── btc_price_predictions.csv       ← Predicciones vs real de BTC
├── cryptovision_report.txt         ← Reporte completo en texto
└── charts/
    ├── 01_main_dashboard.png       ← Dashboard principal (8 paneles)
    ├── 02_btc_deepdive.png         ← Análisis técnico profundo BTC
    └── 03_portfolio_analysis.png   ← Heatmap mensual + distribución
```

## Stack

- **Python 3.9+**
- **Pandas / NumPy** — ingeniería de datos y features
- **Scikit-learn** — RandomForest, GradientBoosting, KMeans, StandardScaler
- **Matplotlib / Seaborn** — visualizaciones con tema oscuro personalizado

---

> ⚠️ Los datos son **sintéticos**. Este proyecto no constituye asesoría financiera.
