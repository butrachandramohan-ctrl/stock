"""Background LSTM model training orchestrator with epoch-level progress tracking."""

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from services.evaluation_service import (
    compare_with_baselines,
    compute_permutation_importance,
    evaluate_predictions,
)
from services.lstm_model import build_lstm_model, set_reproducible_seeds
from services.model_storage import MODEL_FILENAME, save_model_artifacts
from services.sequence_generator import inverse_transform_close, prepare_chronological_splits

MODEL_VERSION = "v2.0-stacked-lstm"

_training_lock = threading.Lock()
_training_state: dict[str, Any] = {
    "status": "idle",
    "current_epoch": 0,
    "total_epochs": 0,
    "latest_loss": None,
    "latest_val_loss": None,
    "latest_mae": None,
    "latest_val_mae": None,
    "history": [],
    "started_at": None,
    "completed_at": None,
    "duration_seconds": None,
    "error": None,
    "dataset_id": None,
    "dataset_fingerprint": None,
    "company_name": None,
    "ticker": None,
}


def get_training_status() -> dict[str, Any]:
    """Return a thread-safe snapshot of the current training job state."""
    with _training_lock:
        return {
            **{k: v for k, v in _training_state.items() if k != "history"},
            "history": list(_training_state["history"]),
        }


def is_training_running() -> bool:
    """Return True if a training job is currently in progress."""
    with _training_lock:
        return _training_state["status"] == "running"


def start_training_job(
    df: pd.DataFrame,
    config: dict[str, Any],
    model_dir: Path,
    dataset_id: str,
    dataset_fingerprint: str,
    company_name: Optional[str] = None,
    ticker: Optional[str] = None,
    company_profile: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Validate splits synchronously, then launch LSTM training in a background thread."""
    with _training_lock:
        if _training_state["status"] == "running":
            raise RuntimeError("A model training job is already running.")

    prepared = prepare_chronological_splits(
        df=df,
        features=config["features"],
        target=config["target_column"],
        train_ratio=float(config["train_ratio"]),
        val_ratio=float(config["val_ratio"]),
        lookback=int(config["lookback_window"]),
    )

    total_epochs = int(config["epochs"])
    started_at = datetime.now(timezone.utc).isoformat()

    with _training_lock:
        _training_state.update(
            {
                "status": "running",
                "current_epoch": 0,
                "total_epochs": total_epochs,
                "latest_loss": None,
                "latest_val_loss": None,
                "latest_mae": None,
                "latest_val_mae": None,
                "history": [],
                "started_at": started_at,
                "completed_at": None,
                "duration_seconds": None,
                "error": None,
                "dataset_id": dataset_id,
                "dataset_fingerprint": dataset_fingerprint,
                "company_name": company_name,
                "ticker": ticker,
            }
        )

    thread = threading.Thread(
        target=_run_training_worker,
        args=(prepared, config, model_dir, dataset_id, dataset_fingerprint, company_name, ticker, company_profile),
        daemon=True,
    )
    thread.start()

    return get_training_status()


def _run_training_worker(
    prepared: dict[str, Any],
    config: dict[str, Any],
    model_dir: Path,
    dataset_id: str,
    dataset_fingerprint: str,
    company_name: Optional[str],
    ticker: Optional[str],
    company_profile: Optional[dict[str, Any]],
) -> None:
    """Execute Keras LSTM training, checkpointing, evaluation, baselines, and artifact saving."""
    t0 = time.perf_counter()
    try:
        from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

        set_reproducible_seeds(int(config.get("random_seed", 42)))

        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / MODEL_FILENAME

        lookback = int(prepared["lookback"])
        n_features = len(prepared["features"])
        model = build_lstm_model(lookback=lookback, n_features=n_features, config=config)

        class ProgressCallback(Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                entry = {
                    "epoch": int(epoch + 1),
                    "loss": round(float(logs.get("loss", 0.0)), 6),
                    "val_loss": round(float(logs.get("val_loss", 0.0)), 6),
                    "mae": round(float(logs.get("mae", 0.0)), 6),
                    "val_mae": round(float(logs.get("val_mae", 0.0)), 6),
                }
                with _training_lock:
                    _training_state["current_epoch"] = entry["epoch"]
                    _training_state["latest_loss"] = entry["loss"]
                    _training_state["latest_val_loss"] = entry["val_loss"]
                    _training_state["latest_mae"] = entry["mae"]
                    _training_state["latest_val_mae"] = entry["val_mae"]
                    _training_state["history"].append(entry)

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
            ProgressCallback(),
        ]

        model.fit(
            prepared["X_train"],
            prepared["y_train"],
            validation_data=(prepared["X_val"], prepared["y_val"]),
            epochs=int(config["epochs"]),
            batch_size=int(config["batch_size"]),
            shuffle=False,
            verbose=0,
            callbacks=callbacks,
        )

        scaled_test_preds = model.predict(prepared["X_test"], verbose=0).reshape(-1)
        if np.isnan(scaled_test_preds).any():
            raise RuntimeError("Model produced NaN predictions during test evaluation.")

        predicted_prices = inverse_transform_close(
            scaled_test_preds,
            prepared["scaler"],
            n_features=n_features,
            target_idx=prepared["target_idx"],
        )
        actual_prices = prepared["actual_test_prices"]
        eval_result = evaluate_predictions(actual_prices, predicted_prices)
        baselines = compare_with_baselines(
            actual_prices,
            predicted_prices,
            prepared["test_prev_close"],
            prepared["test_prev_sma20"],
        )
        feature_importance = compute_permutation_importance(
            model,
            prepared["X_test"],
            prepared["y_test"],
            prepared["features"],
            seed=int(config.get("random_seed", 42)),
        )

        duration = round(time.perf_counter() - t0, 2)
        completed_at = datetime.now(timezone.utc).isoformat()

        with _training_lock:
            history_snapshot = list(_training_state["history"])

        metadata = {
            "model_version": MODEL_VERSION,
            "company_name": company_name or (company_profile or {}).get("company_name"),
            "ticker": ticker or (company_profile or {}).get("ticker"),
            "company_profile": company_profile,
            "dataset_id": dataset_id,
            "dataset_fingerprint": dataset_fingerprint,
            "features": prepared["features"],
            "target_column": prepared["target_column"],
            "target_idx": prepared["target_idx"],
            "lookback_window": lookback,
            "hyperparameters": {
                "lstm_units_1": int(config.get("lstm_units_1", 128)),
                "lstm_units_2": int(config.get("lstm_units_2", 64)),
                "dropout_rate": float(config.get("dropout_rate", 0.2)),
                "dense_units": int(config.get("dense_units", 32)),
                "learning_rate": float(config.get("learning_rate", 0.001)),
                "loss": str(config.get("loss", "huber")),
                "epochs": int(config.get("epochs", 50)),
                "batch_size": int(config.get("batch_size", 32)),
                "random_seed": int(config.get("random_seed", 42)),
            },
            "split_config": {
                "train_ratio": float(config["train_ratio"]),
                "val_ratio": float(config["val_ratio"]),
                "test_ratio": round(1.0 - float(config["train_ratio"]) - float(config["val_ratio"]), 4),
            },
            "split_info": prepared["split_info"],
            "recursive_feature_stats": {
                "avg_upper_wick_ratio": prepared["avg_upper_wick_ratio"],
                "avg_lower_wick_ratio": prepared["avg_lower_wick_ratio"],
                "strategy": (
                    "Open_t = Close_{t-1}; High_t & Low_t derived from training-only median wick ratios; "
                    "Volume_t = trailing 20-day mean; all technical indicators (SMA_20, SMA_50, EMA_20, "
                    "RSI_14, MACD, Bollinger Bands, Rolling_Vol_20) are recomputed causally at each step."
                ),
            },
            "scaling_documentation": {
                "scaled_columns": prepared["features"],
                "scaler_type": "MinMaxScaler(0, 1)",
                "fitted_on": "Chronological training split only",
                "inverse_transform_target": "Close",
            },
            "training_history": history_snapshot,
            "evaluation_metrics": eval_result["metrics"],
            "baseline_comparison": baselines,
            "feature_importance": feature_importance,
            "technical_indicators_tail": prepared["technical_indicators_tail"],
            "test_predictions": {
                "dates": prepared["dates_test"],
                "actual_prices": [round(float(v), 2) for v in actual_prices],
                "predicted_prices": [round(float(v), 2) for v in predicted_prices],
                "errors": eval_result["errors"],
            },
            "trained_at": completed_at,
            "duration_seconds": duration,
        }

        save_model_artifacts(model_dir, scaler=prepared["scaler"], metadata=metadata, model=model)

        with _training_lock:
            _training_state["status"] = "completed"
            _training_state["completed_at"] = completed_at
            _training_state["duration_seconds"] = duration

    except Exception as exc:
        duration = round(time.perf_counter() - t0, 2)
        with _training_lock:
            _training_state["status"] = "failed"
            _training_state["error"] = str(exc)
            _training_state["completed_at"] = datetime.now(timezone.utc).isoformat()
            _training_state["duration_seconds"] = duration
