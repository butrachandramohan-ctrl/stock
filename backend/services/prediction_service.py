"""Test-set evaluation prediction and multi-step recursive forecasting with indicator recalculation."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from services.evaluation_service import evaluate_predictions
from services.feature_engineering import engineer_features
from services.model_storage import append_prediction_history, load_model_and_scaler
from services.sequence_generator import inverse_transform_close, prepare_chronological_splits


def _generate_projected_trading_days(last_date_str: str, horizon: int) -> list[dict[str, Any]]:
    """Generate sequential weekday trading-day labels (projected, skipping Sat/Sun)."""
    base_dt = pd.to_datetime(last_date_str)
    results = []
    cursor = base_dt
    step = 0
    while step < horizon:
        cursor = cursor + timedelta(days=1)
        if cursor.weekday() < 5:
            step += 1
            results.append(
                {
                    "trading_day_offset": step,
                    "label": f"T+{step} ({cursor.strftime('%Y-%m-%d')})",
                    "projected_date": cursor.strftime("%Y-%m-%d"),
                }
            )
    return results


def run_test_prediction(
    df: pd.DataFrame,
    model_dir: Path,
    dataset_fingerprint: str,
    expected_company: Optional[str] = None,
    expected_ticker: Optional[str] = None,
) -> dict[str, Any]:
    """Generate predictions on the chronological held-out test set using saved artifacts."""
    model, scaler, metadata = load_model_and_scaler(
        model_dir,
        expected_fingerprint=dataset_fingerprint,
        expected_company=expected_company,
        expected_ticker=expected_ticker,
    )

    split_cfg = metadata["split_config"]
    prepared = prepare_chronological_splits(
        df=df,
        features=metadata["features"],
        target=metadata["target_column"],
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        lookback=int(metadata["lookback_window"]),
        scaler=scaler,
    )

    scaled_preds = model.predict(prepared["X_test"], verbose=0).reshape(-1)
    predicted_prices = inverse_transform_close(
        scaled_preds,
        scaler=scaler,
        n_features=len(metadata["features"]),
        target_idx=int(metadata["target_idx"]),
    )
    actual_prices = prepared["actual_test_prices"]
    eval_result = evaluate_predictions(actual_prices, predicted_prices)

    return {
        "dates": prepared["dates_test"],
        "actual_prices": [round(float(v), 2) for v in actual_prices],
        "predicted_prices": [round(float(v), 2) for v in predicted_prices],
        "errors": eval_result["errors"],
        "metrics": eval_result["metrics"],
        "baseline_comparison": metadata.get("baseline_comparison"),
        "feature_importance": metadata.get("feature_importance"),
        "test_period": prepared["split_info"]["test_period"],
        "dataset_date_range": prepared["split_info"]["dataset_date_range"],
    }


def run_future_forecast(
    df: pd.DataFrame,
    model_dir: Path,
    dataset_fingerprint: str,
    horizon: int = 7,
    expected_company: Optional[str] = None,
    expected_ticker: Optional[str] = None,
) -> dict[str, Any]:
    """Generate recursive multi-step forecasts, recomputing technical indicators at each step."""
    if horizon < 1 or horizon > 60:
        raise ValueError("Forecast horizon must be between 1 and 60 trading days.")

    model, scaler, metadata = load_model_and_scaler(
        model_dir,
        expected_fingerprint=dataset_fingerprint,
        expected_company=expected_company,
        expected_ticker=expected_ticker,
    )

    features = metadata["features"]
    target_idx = int(metadata["target_idx"])
    lookback = int(metadata["lookback_window"])
    n_features = len(features)

    # Keep enough raw OHLCV history (at least lookback + 60 rows) so SMA_50 and indicators stay accurate
    raw_work = df.copy()
    raw_work["_dt"] = pd.to_datetime(raw_work["Date"], errors="coerce")
    raw_work = raw_work.dropna(subset=["_dt"]).sort_values("_dt", ascending=True, kind="mergesort").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        raw_work[col] = pd.to_numeric(raw_work[col], errors="coerce")
    raw_work[["Open", "High", "Low", "Close", "Volume"]] = raw_work[["Open", "High", "Low", "Close", "Volume"]].ffill()
    raw_work = raw_work.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)

    if len(raw_work) < lookback + 20:
        raise ValueError(f"Dataset has {len(raw_work)} rows; at least {lookback + 20} rows are required for indicators and lookback.")

    # Use recent window for indicator computation
    ohlcv_buffer = raw_work[["Date", "Open", "High", "Low", "Close", "Volume"]].iloc[-(lookback + 80) :].copy()
    last_date = str(ohlcv_buffer["Date"].iloc[-1])
    latest_close = round(float(ohlcv_buffer["Close"].iloc[-1]), 2)

    wick_stats = metadata.get("recursive_feature_stats", {})
    upper_wick = float(wick_stats.get("avg_upper_wick_ratio", 0.01))
    lower_wick = float(wick_stats.get("avg_lower_wick_ratio", 0.01))
    test_rmse = float((metadata.get("evaluation_metrics") or {}).get("rmse") or 0.0)

    projected_days = _generate_projected_trading_days(last_date, horizon)
    forecasts: list[dict[str, Any]] = []

    for step_idx in range(horizon):
        feat_df = engineer_features(ohlcv_buffer, drop_warmup=True, active_features=features)
        window_raw = feat_df[features].iloc[-lookback:].to_numpy(dtype=np.float64)
        window_scaled = scaler.transform(window_raw).reshape(1, lookback, n_features).astype(np.float32)

        pred_scaled = float(model.predict(window_scaled, verbose=0)[0, 0])
        pred_close = float(
            inverse_transform_close(np.array([pred_scaled]), scaler, n_features=n_features, target_idx=target_idx)[0]
        )
        pred_close = max(0.01, pred_close)

        prev_close = float(ohlcv_buffer["Close"].iloc[-1])
        trailing_volume = float(max(0.0, ohlcv_buffer["Volume"].iloc[-20:].mean()))
        next_open = prev_close
        next_high = max(next_open, pred_close) * (1.0 + upper_wick)
        next_low = max(0.01, min(next_open, pred_close) * (1.0 - lower_wick))

        day_meta = projected_days[step_idx]
        # Calibrated 95% uncertainty band from out-of-sample test RMSE * sqrt(horizon_step)
        margin_95 = 1.96 * test_rmse * float(np.sqrt(step_idx + 1)) if test_rmse > 0 else 0.0

        forecasts.append(
            {
                "trading_day": day_meta["trading_day_offset"],
                "label": day_meta["label"],
                "projected_date": day_meta["projected_date"],
                "predicted_close": round(pred_close, 2),
                "lower_95": round(max(0.01, pred_close - margin_95), 2) if margin_95 > 0 else None,
                "upper_95": round(pred_close + margin_95, 2) if margin_95 > 0 else None,
            }
        )

        # Append predicted OHLCV bar so technical indicators are recomputed for the next step
        new_row = pd.DataFrame(
            [
                {
                    "Date": day_meta["projected_date"],
                    "Open": next_open,
                    "High": next_high,
                    "Low": next_low,
                    "Close": pred_close,
                    "Volume": trailing_volume,
                }
            ]
        )
        ohlcv_buffer = pd.concat([ohlcv_buffer, new_row], ignore_index=True)

    tail_len = min(60, len(raw_work))
    historical_tail = {
        "dates": raw_work["Date"].iloc[-tail_len:].astype(str).tolist(),
        "close": [round(float(v), 2) for v in raw_work["Close"].iloc[-tail_len:]],
    }

    generated_at = datetime.now(timezone.utc).isoformat()
    result = {
        "generated_at": generated_at,
        "company_name": metadata.get("company_name"),
        "ticker": metadata.get("ticker"),
        "model_version": metadata.get("model_version"),
        "dataset_id": metadata["dataset_id"],
        "horizon_trading_days": horizon,
        "latest_historical_date": last_date,
        "latest_historical_close": latest_close,
        "forecasts": forecasts,
        "historical_tail": historical_tail,
        "feature_strategy": wick_stats.get("strategy"),
        "uncertainty_disclaimer": (
            "Recursive multi-step forecasts recompute technical indicators from predicted closes at each step; "
            "uncertainty bands are calibrated from out-of-sample test RMSE (±1.96 * RMSE * sqrt(step)) and grow with horizon. "
            "Projected dates skip weekends and do not account for exchange holidays. These are analytical estimates, not guaranteed prices."
        ),
        "evaluation_metrics": metadata.get("evaluation_metrics"),
        "model_config": metadata.get("hyperparameters"),
    }

    append_prediction_history(
        model_dir,
        {
            "generated_at": generated_at,
            "company_name": metadata.get("company_name"),
            "ticker": metadata.get("ticker"),
            "dataset_id": metadata["dataset_id"],
            "horizon_trading_days": horizon,
            "latest_historical_close": latest_close,
            "final_predicted_close": forecasts[-1]["predicted_close"],
            "forecasts": forecasts,
        },
    )

    return result
