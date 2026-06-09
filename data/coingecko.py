"""
CryptoVision - Fetcher de datos reales desde CoinGecko API (gratis, sin API key)
Fallback automático a datos sintéticos si no hay red.
"""
import time
import json
import urllib.request
import urllib.error
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

COIN_IDS = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "BNB": "binancecoin",
    "ADA": "cardano",
}

CACHE_DIR = Path(__file__).parent.parent / "output" / "cache"
CACHE_TTL_HOURS = 6


def _cache_path(coin: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{coin}_ohlc.json"


def _cache_valid(path: Path) -> bool:
    if not path.exists():
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours < CACHE_TTL_HOURS


def fetch_coin_ohlc(coin: str, days: int = 365) -> pd.DataFrame | None:
    """
    Descarga datos OHLC diarios de CoinGecko.
    Devuelve DataFrame o None si falla.
    """
    cache = _cache_path(coin)
    if _cache_valid(cache):
        with open(cache) as f:
            raw = json.load(f)
        print(f"    {coin}: usando caché ({cache.name})")
    else:
        coin_id = COIN_IDS[coin]
        url = (
            f"https://api.coingecko.com/api/v3/coins/{coin_id}/ohlc"
            f"?vs_currency=usd&days={days}"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CryptoVision/1.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = json.loads(r.read())
            with open(cache, "w") as f:
                json.dump(raw, f)
            print(f"    {coin}: descargado desde CoinGecko ✓")
            time.sleep(1.2)          # respetar rate-limit free tier
        except (urllib.error.URLError, Exception) as e:
            print(f"    {coin}: API no disponible ({e})")
            return None

    if not raw:
        return None

    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms").dt.normalize()
    df = df.drop(columns=["timestamp"]).drop_duplicates("date").sort_values("date")

    # CoinGecko OHLC no incluye volumen — lo aproximamos con volatilidad * precio
    df["volume"] = (
        (df["high"] - df["low"]) / df["close"] * df["close"] * np.random.lognormal(0, 0.3, len(df))
    )
    df["coin"] = coin
    return df[["date", "open", "high", "low", "close", "volume", "coin"]]


def fetch_all_coins(days: int = 365) -> tuple[pd.DataFrame, bool]:
    """
    Intenta descargar todas las monedas.
    Retorna (DataFrame, real_data: bool).
    """
    frames = []
    for coin in COIN_IDS:
        result = fetch_coin_ohlc(coin, days)
        if result is not None:
            frames.append(result)

    if frames:
        return pd.concat(frames, ignore_index=True), True
    return pd.DataFrame(), False
