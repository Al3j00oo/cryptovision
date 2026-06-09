"""
CryptoVision - Modelos ML (v2: sin data leakage, clusters semánticos, persistencia joblib)
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, mean_absolute_percentage_error
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).parent.parent / "output" / "models"

FEATURE_COLS = [
    "rsi", "macd", "macd_signal", "bb_width",
    "return_1d", "return_7d", "volatility_14d",
    "sma_7", "sma_30",
]


# ── Modelo 1: Clasificador de señal (BUY / HOLD / SELL) ──────────────────────
def build_signal_labels(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    df = df.copy()
    future_return = df.groupby("coin")["close"].transform(
        lambda x: x.shift(-horizon).div(x) - 1
    )
    df["signal"] = pd.cut(
        future_return,
        bins=[-np.inf, -0.03, 0.03, np.inf],
        labels=["SELL", "HOLD", "BUY"],
    )
    return df.dropna(subset=["signal"] + FEATURE_COLS)


def train_signal_model(df: pd.DataFrame):
    df = build_signal_labels(df)
    X = df[FEATURE_COLS].values
    y = df["signal"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # FIX: scaler fit solo en train — pipeline evita leakage
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
        )),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    importances = pd.Series(
        pipeline.named_steps["clf"].feature_importances_,
        index=FEATURE_COLS,
    ).sort_values(ascending=False)

    # Persistencia
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "signal_classifier.joblib")

    return pipeline, report, importances


# ── Modelo 2: Predicción de precio (regresión, features desfasados) ──────────
def train_price_model(df: pd.DataFrame, coin: str = "BTC"):
    g = df[df["coin"] == coin].sort_values("date").copy()

    # FIX: features de t → predice close de t+1 (shift correcto)
    target = g["close"].shift(-1)
    # Descartamos la última fila (sin target) ANTES de escalar
    valid = g[FEATURE_COLS].copy()
    valid["_target"] = target
    valid = valid.dropna()

    X = valid[FEATURE_COLS].values
    y = valid["_target"].values
    dates = g["date"].iloc[: len(y)].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # FIX: scaler fit solo en X_train
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    predictions = pd.DataFrame({
        "date":      dates[split:],
        "actual":    y_test,
        "predicted": y_pred,
    })

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, MODELS_DIR / "price_regressor_btc.joblib")

    return model, scaler, mape, predictions


# ── Modelo 3: Clustering semántico de regímenes ───────────────────────────────
def cluster_market_regimes(df: pd.DataFrame, n_clusters: int = 4):
    """
    Agrupa días en regímenes. Nombres asignados por centroide
    (retorno promedio del cluster), no por índice fijo.
    """
    pivot = df.pivot_table(index="date", columns="coin", values="return_1d")
    pivot = pivot.dropna(how="any")

    scaler = StandardScaler()
    X = scaler.fit_transform(pivot)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    regime_df = pd.DataFrame({"date": pivot.index, "regime": labels})

    # FIX: asignar nombre según retorno promedio real del cluster
    pivot_raw = pivot.copy()
    pivot_raw["regime"] = labels
    cluster_returns = pivot_raw.groupby("regime").mean().mean(axis=1).sort_values()

    # Mapeo semántico por posición en ranking de retorno
    n = len(cluster_returns)
    semantic = {}
    for rank, (cluster_id, _) in enumerate(cluster_returns.items()):
        if rank == 0:
            semantic[cluster_id] = "Bear Crash"
        elif rank == n - 1:
            semantic[cluster_id] = "Bull Rally"
        else:
            # Distinguir sideways vs alta volatilidad por std del centroide
            std_val = pivot_raw[pivot_raw["regime"] == cluster_id].drop(columns="regime").std().mean()
            semantic[cluster_id] = "High Volatility" if std_val > cluster_returns.std() else "Sideways"

    regime_df["regime_name"] = regime_df["regime"].map(semantic)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"km": km, "scaler": scaler, "semantic_map": semantic},
                MODELS_DIR / "regime_clustering.joblib")

    return regime_df, km, scaler


# ── Inferencia: cargar modelos guardados ─────────────────────────────────────
def load_signal_model():
    path = MODELS_DIR / "signal_classifier.joblib"
    if path.exists():
        return joblib.load(path)
    raise FileNotFoundError("Modelo no encontrado. Corre main.py primero.")


def load_price_model(coin: str = "BTC"):
    path = MODELS_DIR / f"price_regressor_{coin.lower()}.joblib"
    if path.exists():
        return joblib.load(path)
    raise FileNotFoundError("Modelo no encontrado. Corre main.py primero.")


def predict_signal(features_df: pd.DataFrame) -> np.ndarray:
    """Predice señales BUY/HOLD/SELL para nuevas filas."""
    pipeline = load_signal_model()
    return pipeline.predict(features_df[FEATURE_COLS].values)
