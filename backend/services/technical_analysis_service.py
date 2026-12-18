"""Deterministic technical stock analysis calculated strictly from uploaded historical CSV."""

from typing import Any

import numpy as np
import pandas as pd

from services.feature_engineering import engineer_features


def compute_technical_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive technical indicators, trend signals, and support/resistance from CSV."""
    if df is None or df.empty:
        raise ValueError("Dataset is empty; cannot compute technical analysis.")

    work = df.copy()
    work["_dt"] = pd.to_datetime(work["Date"], errors="coerce")
    work = work.dropna(subset=["_dt"]).sort_values("_dt", ascending=True, kind="mergesort").reset_index(drop=True)

    for col in ["Open", "High", "Low", "Close"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    has_volume = "Volume" in work.columns and pd.to_numeric(work["Volume"], errors="coerce").notna().any()
    if has_volume:
        work["Volume"] = pd.to_numeric(work["Volume"], errors="coerce").ffill().fillna(0.0)
    else:
        work["Volume"] = 0.0

    work[["Open", "High", "Low", "Close"]] = work[["Open", "High", "Low", "Close"]].ffill()
    work = work.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)

    if len(work) < 20:
        raise ValueError("At least 20 valid historical observations are required for technical analysis.")

    feat_df = engineer_features(work, drop_warmup=False)
    close = feat_df["Close"]
    high = feat_df["High"]
    low = feat_df["Low"]

    # SMA 200 if sufficient data exists
    sma_200_series = close.rolling(window=200, min_periods=200).mean()
    latest_sma_200 = round(float(sma_200_series.iloc[-1]), 2) if pd.notna(sma_200_series.iloc[-1]) else None

    # Average True Range (ATR 14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14_series = tr.rolling(window=14, min_periods=14).mean()
    latest_atr_14 = round(float(atr_14_series.iloc[-1]), 2) if pd.notna(atr_14_series.iloc[-1]) else None

    latest_close = round(float(close.iloc[-1]), 2)
    latest_sma_20 = round(float(feat_df["SMA_20"].iloc[-1]), 2) if pd.notna(feat_df["SMA_20"].iloc[-1]) else None
    latest_sma_50 = round(float(feat_df["SMA_50"].iloc[-1]), 2) if pd.notna(feat_df["SMA_50"].iloc[-1]) else None
    latest_ema_20 = round(float(feat_df["EMA_20"].iloc[-1]), 2) if pd.notna(feat_df["EMA_20"].iloc[-1]) else None
    latest_rsi_14 = round(float(feat_df["RSI_14"].iloc[-1]), 2) if pd.notna(feat_df["RSI_14"].iloc[-1]) else None
    latest_macd = round(float(feat_df["MACD"].iloc[-1]), 4) if pd.notna(feat_df["MACD"].iloc[-1]) else None
    latest_bb_upper = round(float(feat_df["BB_Upper"].iloc[-1]), 2) if pd.notna(feat_df["BB_Upper"].iloc[-1]) else None
    latest_bb_lower = round(float(feat_df["BB_Lower"].iloc[-1]), 2) if pd.notna(feat_df["BB_Lower"].iloc[-1]) else None

    daily_ret = feat_df["Daily_Return"].dropna()
    ann_volatility = round(float(daily_ret.std() * np.sqrt(252) * 100.0), 2) if len(daily_ret) > 1 else None
    overall_return = round(float(((close.iloc[-1] / close.iloc[0]) - 1.0) * 100.0), 2) if close.iloc[0] > 0 else None

    cum_max = close.cummax()
    drawdown = ((close - cum_max) / cum_max) * 100.0
    max_drawdown = round(float(drawdown.min()), 2) if not drawdown.empty else None

    # Support & Resistance (20-day and 60-day swing levels)
    win20 = feat_df.iloc[-min(20, len(feat_df)) :]
    win60 = feat_df.iloc[-min(60, len(feat_df)) :]
    support_20 = round(float(win20["Low"].min()), 2)
    resistance_20 = round(float(win20["High"].max()), 2)
    support_60 = round(float(win60["Low"].min()), 2)
    resistance_60 = round(float(win60["High"].max()), 2)

    # Trend classification
    short_term = "Bullish" if (latest_sma_20 is not None and latest_close > latest_sma_20) else "Bearish"
    medium_term = (
        "Bullish"
        if (latest_sma_20 is not None and latest_sma_50 is not None and latest_sma_20 > latest_sma_50)
        else ("Bearish" if (latest_sma_20 is not None and latest_sma_50 is not None) else "Insufficient data")
    )
    long_term = (
        "Bullish"
        if (latest_sma_200 is not None and latest_close > latest_sma_200)
        else ("Bearish" if latest_sma_200 is not None else "Insufficient data (<200 rows)")
    )

    momentum_signal = "Neutral"
    if latest_rsi_14 is not None:
        if latest_rsi_14 >= 70:
            momentum_signal = "Overbought (RSI >= 70)"
        elif latest_rsi_14 <= 30:
            momentum_signal = "Oversold (RSI <= 30)"
        elif latest_rsi_14 > 55:
            momentum_signal = "Bullish Momentum"
        elif latest_rsi_14 < 45:
            momentum_signal = "Bearish Momentum"

    volume_trend = "Not available (no Volume column)"
    if has_volume and len(feat_df) >= 20:
        vol_recent = float(feat_df["Volume"].iloc[-5:].mean())
        vol_20 = float(feat_df["Volume"].iloc[-20:].mean())
        if vol_20 > 0:
            ratio = vol_recent / vol_20
            volume_trend = f"{'Above' if ratio >= 1.1 else ('Below' if ratio <= 0.9 else 'In line with')} 20-day average ({ratio:.2f}x)"

    tail_len = min(90, len(feat_df))
    tail_df = feat_df.iloc[-tail_len:]

    return {
        "dataset_date_range": {
            "start": str(feat_df["Date"].iloc[0]),
            "end": str(feat_df["Date"].iloc[-1]),
            "total_records": int(len(feat_df)),
        },
        "disclaimer": "Calculated strictly from uploaded historical CSV dataset; does not represent live market conditions.",
        "latest_indicators": {
            "latest_close": latest_close,
            "sma_20": latest_sma_20,
            "sma_50": latest_sma_50,
            "sma_200": latest_sma_200,
            "ema_20": latest_ema_20,
            "rsi_14": latest_rsi_14,
            "macd": latest_macd,
            "bb_upper": latest_bb_upper,
            "bb_lower": latest_bb_lower,
            "atr_14": latest_atr_14,
            "annualized_volatility_pct": ann_volatility,
            "overall_period_return_pct": overall_return,
            "max_drawdown_pct": max_drawdown,
            "volume_trend": volume_trend,
        },
        "trends_and_levels": {
            "short_term_trend": short_term,
            "medium_term_trend": medium_term,
            "long_term_trend": long_term,
            "momentum": momentum_signal,
            "support_20d": support_20,
            "resistance_20d": resistance_20,
            "support_60d": support_60,
            "resistance_60d": resistance_60,
        },
        "series": {
            "dates": tail_df["Date"].astype(str).tolist(),
            "close": [round(float(v), 2) for v in tail_df["Close"]],
            "sma_20": [None if pd.isna(v) else round(float(v), 2) for v in tail_df["SMA_20"]],
            "sma_50": [None if pd.isna(v) else round(float(v), 2) for v in tail_df["SMA_50"]],
            "rsi_14": [None if pd.isna(v) else round(float(v), 2) for v in tail_df["RSI_14"]],
        },
    }
