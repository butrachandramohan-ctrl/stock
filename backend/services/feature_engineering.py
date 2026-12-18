"""Causal technical indicator feature engineering without look-ahead bias."""

import numpy as np
import pandas as pd

ENGINEERED_FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Daily_Return",
    "Price_Change",
    "SMA_20",
    "SMA_50",
    "EMA_20",
    "RSI_14",
    "MACD",
    "BB_Upper",
    "BB_Lower",
    "Rolling_Vol_20",
]


def select_features_for_dataset(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Select active engineered features based on dataset length, disabling SMA_50 on short series."""
    n = len(df) if df is not None else 0
    disabled: list[str] = []
    features = list(ENGINEERED_FEATURES)
    if n < 150 and "SMA_50" in features:
        features.remove("SMA_50")
        disabled.append("SMA_50 (disabled: dataset has fewer than 150 rows; preserves 30 additional historical rows)")
    return features, disabled


def engineer_features(
    df: pd.DataFrame,
    drop_warmup: bool = True,
    active_features: list[str] | None = None,
) -> pd.DataFrame:
    """Compute causal OHLCV technical indicators using only past/present observations.

    All indicators at row t depend strictly on rows <= t (zero look-ahead bias).
    """
    work = df.copy()
    work["_dt"] = pd.to_datetime(work["Date"], errors="coerce")
    work = work.dropna(subset=["_dt"]).sort_values("_dt", ascending=True, kind="mergesort").reset_index(drop=True)

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work[["Open", "High", "Low", "Close", "Volume"]] = work[["Open", "High", "Low", "Close", "Volume"]].ffill()

    close = work["Close"]

    # Daily percentage return & price change
    work["Daily_Return"] = close.pct_change().replace([np.inf, -np.inf], np.nan)
    work["Price_Change"] = close.diff()

    # Moving averages
    work["SMA_20"] = close.rolling(window=20, min_periods=20).mean()
    work["SMA_50"] = close.rolling(window=50, min_periods=50).mean()
    work["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # Causal RSI 14 (Wilder-style EWM)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    work["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0, RSI is 100; when both 0, 50
    work.loc[(avg_loss == 0) & (avg_gain > 0), "RSI_14"] = 100.0
    work.loc[(avg_loss == 0) & (avg_gain == 0), "RSI_14"] = 50.0

    # MACD (EMA 12 - EMA 26)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    work["MACD"] = ema_12 - ema_26

    # Bollinger Bands (20-day SMA +/- 2 std)
    std_20 = close.rolling(window=20, min_periods=20).std()
    work["BB_Upper"] = work["SMA_20"] + (2.0 * std_20)
    work["BB_Lower"] = work["SMA_20"] - (2.0 * std_20)

    # 20-day rolling volatility of daily returns
    work["Rolling_Vol_20"] = work["Daily_Return"].rolling(window=20, min_periods=20).std()

    if drop_warmup:
        cols_to_check = [c for c in (active_features or ENGINEERED_FEATURES) if c in work.columns]
        work = work.dropna(subset=cols_to_check).reset_index(drop=True)

    return work
