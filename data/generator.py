"""
CryptoVision - Generador de datos sintéticos de mercado cripto
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

COINS = {
    "BTC": {"base": 45000, "volatility": 0.03, "trend": 0.0002},
    "ETH": {"base": 2800,  "volatility": 0.04, "trend": 0.0003},
    "SOL": {"base": 120,   "volatility": 0.06, "trend": 0.0004},
    "BNB": {"base": 380,   "volatility": 0.035,"trend": 0.0001},
    "ADA": {"base": 0.55,  "volatility": 0.05, "trend": 0.00015},
}

def generate_ohlcv(coin: str, days: int = 365, seed: int = 42) -> pd.DataFrame:
    """Genera datos OHLCV realistas con tendencia + ruido + ciclos."""
    np.random.seed(seed + hash(coin) % 1000)
    cfg = COINS[coin]
    
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    
    # Movimiento browniano geométrico + ciclos
    returns = np.random.normal(cfg["trend"], cfg["volatility"], days)
    cycle = 0.01 * np.sin(np.linspace(0, 4 * np.pi, days))  # ciclo de mercado
    returns += cycle
    
    prices = cfg["base"] * np.cumprod(1 + returns)
    
    # OHLCV
    noise = np.random.uniform(0.005, 0.02, days)
    opens  = prices * (1 + np.random.normal(0, 0.005, days))
    highs  = prices * (1 + noise)
    lows   = prices * (1 - noise)
    closes = prices
    volumes = np.random.lognormal(mean=np.log(cfg["base"] * 1000), sigma=0.4, size=days)

    df = pd.DataFrame({
        "date": dates, "open": opens, "high": highs,
        "low": lows, "close": closes, "volume": volumes, "coin": coin
    })
    return df


def generate_all_coins(days: int = 365) -> pd.DataFrame:
    frames = [generate_ohlcv(coin, days) for coin in COINS]
    return pd.concat(frames, ignore_index=True)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega indicadores técnicos por moneda."""
    result = []
    for coin, grp in df.groupby("coin"):
        g = grp.sort_values("date").copy()
        c = g["close"]
        
        # Medias móviles
        g["sma_7"]  = c.rolling(7).mean()
        g["sma_30"] = c.rolling(30).mean()
        g["ema_14"] = c.ewm(span=14).mean()
        
        # RSI
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        g["rsi"] = 100 - (100 / (1 + rs))
        
        # MACD
        ema12 = c.ewm(span=12).mean()
        ema26 = c.ewm(span=26).mean()
        g["macd"] = ema12 - ema26
        g["macd_signal"] = g["macd"].ewm(span=9).mean()
        
        # Bollinger Bands
        sma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std()
        g["bb_upper"] = sma20 + 2 * std20
        g["bb_lower"] = sma20 - 2 * std20
        g["bb_width"] = (g["bb_upper"] - g["bb_lower"]) / sma20
        
        # Retornos
        g["return_1d"] = c.pct_change(1)
        g["return_7d"] = c.pct_change(7)
        g["return_30d"] = c.pct_change(30)
        
        # Volatilidad rolling
        g["volatility_14d"] = g["return_1d"].rolling(14).std() * np.sqrt(365)
        
        result.append(g)
    
    return pd.concat(result, ignore_index=True)
