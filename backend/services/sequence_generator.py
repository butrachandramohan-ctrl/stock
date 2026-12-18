"""Chronological dataset splitting, causal feature engineering, and leakage-free scaling."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from services.feature_engineering import (
    ENGINEERED_FEATURES,
    engineer_features,
    select_features_for_dataset,
)

FEATURE_COLUMNS = list(ENGINEERED_FEATURES)
TARGET_COLUMN = "Close"


def recommend_lookback(usable_rows: int) -> dict[str, Any]:
    """Recommend an adaptive lookback window based on usable post-warmup rows."""
    if usable_rows < 40:
        return {"recommended_lookback": None, "recommended_range": "At least 40 usable rows needed"}
    if usable_rows < 100:
        return {"recommended_lookback": 10, "recommended_range": "10–15"}
    if usable_rows < 150:
        return {"recommended_lookback": 15, "recommended_range": "10–20"}
    if usable_rows < 250:
        return {"recommended_lookback": 25, "recommended_range": "20–30"}
    if usable_rows < 500:
        return {"recommended_lookback": 45, "recommended_range": "30–60"}
    return {"recommended_lookback": 60, "recommended_range": "60–90"}


def validate_training_feasibility(
    df: pd.DataFrame,
    lookback: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    features: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact usable rows, warm-up removals, minimum required rows, and recommendations."""
    total_rows = int(len(df)) if df is not None else 0
    selected_features, disabled_indicators = select_features_for_dataset(df)
    if features is not None and len(features) < len(ENGINEERED_FEATURES):
        selected_features = list(features)

    work = engineer_features(df, drop_warmup=True, active_features=selected_features)
    usable_rows = int(len(work))
    rows_removed = max(0, total_rows - usable_rows)

    min_required = int(max(lookback + 15, np.ceil((lookback + 3) / max(train_ratio, 0.1))))
    train_end = int(usable_rows * train_ratio)
    val_end = int(usable_rows * (train_ratio + val_ratio))

    rec = recommend_lookback(usable_rows)
    is_feasible = bool(
        usable_rows >= min_required
        and train_end > lookback + 2
        and val_end > train_end
        and usable_rows > val_end
    )

    message = "Dataset is ready for LSTM training."
    if not is_feasible:
        rec_lb = rec["recommended_lookback"]
        rec_hint = f" Recommended lookback for {usable_rows} usable rows: {rec_lb} (range {rec['recommended_range']})." if rec_lb else " Upload at least 60–100 historical trading rows."
        message = (
            f"Insufficient historical data ({usable_rows} usable rows from {total_rows} uploaded rows after "
            f"{rows_removed}-row indicator warm-up) for lookback={lookback} and "
            f"{int(train_ratio * 100)}/{int(val_ratio * 100)}/{int((1 - train_ratio - val_ratio) * 100)} split. "
            f"At least {min_required} usable rows are required.{rec_hint}"
        )

    return {
        "is_feasible": is_feasible,
        "total_uploaded_rows": total_rows,
        "usable_rows": usable_rows,
        "rows_removed_warmup": rows_removed,
        "disabled_indicators": disabled_indicators,
        "active_features": selected_features,
        "selected_lookback": int(lookback),
        "required_minimum_rows": min_required,
        "recommended_lookback": rec["recommended_lookback"],
        "recommended_range": rec["recommended_range"],
        "message": message,
    }


def prepare_chronological_splits(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET_COLUMN,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    lookback: int = 60,
    scaler: MinMaxScaler | None = None,
) -> dict[str, Any]:
    """Compute causal indicators, split chronologically, and build lookback sequences without leakage."""
    required_raw = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing_raw = [c for c in required_raw if c not in df.columns]
    if missing_raw:
        raise ValueError(f"Dataset is missing required OHLCV columns: {', '.join(missing_raw)}")

    feasibility = validate_training_feasibility(
        df,
        lookback=lookback,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        features=features if (features is not None and scaler is not None) else None,
    )
    if not feasibility["is_feasible"]:
        raise ValueError(feasibility["message"])

    features = list(feasibility["active_features"])
    if target not in features:
        raise ValueError(f"Target column '{target}' must be included in features {features}.")

    work = engineer_features(df, drop_warmup=True, active_features=features)
    n = len(work)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    feature_values = work[features].to_numpy(dtype=np.float64)
    dates = work["Date"].astype(str).tolist()
    target_idx = features.index(target)

    # Fit scaler STRICTLY on training split only
    if scaler is None:
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(feature_values[:train_end])

    scaled_all = scaler.transform(feature_values)

    # Empirical wick ratios from TRAINING data only
    train_df = work.iloc[:train_end]
    oc_max = np.maximum(train_df["Open"].to_numpy(), train_df["Close"].to_numpy())
    oc_min = np.minimum(train_df["Open"].to_numpy(), train_df["Close"].to_numpy())
    upper_wick_ratios = np.where(oc_max > 0, (train_df["High"].to_numpy() - oc_max) / oc_max, 0.0)
    lower_wick_ratios = np.where(oc_min > 0, (oc_min - train_df["Low"].to_numpy()) / oc_min, 0.0)
    avg_upper_wick_ratio = float(np.clip(np.median(upper_wick_ratios), 0.0, 0.05))
    avg_lower_wick_ratio = float(np.clip(np.median(lower_wick_ratios), 0.0, 0.05))

    def _build_windows(start_idx: int, end_idx: int) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
        xs, ys, dts, raw_targets = [], [], [], []
        for i in range(start_idx, end_idx):
            xs.append(scaled_all[i - lookback : i])
            ys.append(scaled_all[i, target_idx])
            dts.append(dates[i])
            raw_targets.append(float(feature_values[i, target_idx]))
        return (
            np.asarray(xs, dtype=np.float32),
            np.asarray(ys, dtype=np.float32),
            dts,
            np.asarray(raw_targets, dtype=np.float64),
        )

    X_train, y_train, dates_train, _ = _build_windows(lookback, train_end)
    X_val, y_val, dates_val, _ = _build_windows(train_end, val_end)
    X_test, y_test, dates_test, raw_test = _build_windows(val_end, n)

    # Causal baselines aligned to test targets: persistence (t-1 Close) & SMA-20 (t-1 SMA_20)
    test_prev_close = np.asarray([float(work["Close"].iloc[i - 1]) for i in range(val_end, n)], dtype=np.float64)
    test_prev_sma20 = np.asarray([float(work["SMA_20"].iloc[i - 1]) for i in range(val_end, n)], dtype=np.float64)

    # Recent indicator series for dashboard charts
    tail_len = min(120, n)
    tail_df = work.iloc[-tail_len:]
    technical_indicators_tail = {
        "dates": tail_df["Date"].astype(str).tolist(),
        "close": [round(float(v), 2) for v in tail_df["Close"]],
        "sma_20": [round(float(v), 2) for v in tail_df["SMA_20"]],
        "sma_50": [None if pd.isna(v) else round(float(v), 2) for v in tail_df["SMA_50"]],
        "ema_20": [round(float(v), 2) for v in tail_df["EMA_20"]],
        "bb_upper": [round(float(v), 2) for v in tail_df["BB_Upper"]],
        "bb_lower": [round(float(v), 2) for v in tail_df["BB_Lower"]],
        "rsi_14": [round(float(v), 2) for v in tail_df["RSI_14"]],
        "macd": [round(float(v), 4) for v in tail_df["MACD"]],
        "rolling_vol_20": [round(float(v), 4) for v in tail_df["Rolling_Vol_20"]],
    }

    return {
        "scaler": scaler,
        "features": features,
        "target_column": target,
        "target_idx": target_idx,
        "lookback": lookback,
        "X_train": X_train,
        "y_train": y_train,
        "dates_train": dates_train,
        "X_val": X_val,
        "y_val": y_val,
        "dates_val": dates_val,
        "X_test": X_test,
        "y_test": y_test,
        "dates_test": dates_test,
        "actual_test_prices": raw_test,
        "test_prev_close": test_prev_close,
        "test_prev_sma20": test_prev_sma20,
        "technical_indicators_tail": technical_indicators_tail,
        "scaled_all": scaled_all,
        "raw_df": work,
        "avg_upper_wick_ratio": avg_upper_wick_ratio,
        "avg_lower_wick_ratio": avg_lower_wick_ratio,
        "split_info": {
            "total_rows": n,
            "train_rows": int(train_end),
            "val_rows": int(val_end - train_end),
            "test_rows": int(n - val_end),
            "train_sequences": int(len(X_train)),
            "val_sequences": int(len(X_val)),
            "test_sequences": int(len(X_test)),
            "dataset_date_range": {"start": dates[0], "end": dates[-1]},
            "train_period": {"start": dates[0], "end": dates[train_end - 1]},
            "val_period": {"start": dates[train_end], "end": dates[val_end - 1]},
            "test_period": {"start": dates[val_end], "end": dates[-1]},
        },
    }


def inverse_transform_close(
    scaled_values: np.ndarray,
    scaler: MinMaxScaler,
    n_features: int,
    target_idx: int,
) -> np.ndarray:
    """Inverse-transform scaled Close values back to the original price scale."""
    arr = np.asarray(scaled_values, dtype=np.float64).reshape(-1)
    dummy = np.zeros((len(arr), n_features), dtype=np.float64)
    dummy[:, target_idx] = arr
    inverted = scaler.inverse_transform(dummy)
    return inverted[:, target_idx]
