"""Flask API routes for company-scoped LSTM training, evaluation, and stock price forecasting."""

from pathlib import Path
from typing import Any, Optional

import pandas as pd
from flask import Blueprint, current_app, jsonify, request

from services.company_profile_service import load_company_profile
from services.csv_service import read_csv_file
from services.model_storage import (
    compute_dataset_fingerprint,
    load_model_metadata,
    load_prediction_history,
    resolve_model_dir,
)
from services.model_training import get_training_status, is_training_running, start_training_job
from services.prediction_service import run_future_forecast, run_test_prediction
from services.sequence_generator import validate_training_feasibility
from utils.file_utils import load_state, resolve_safe_path

prediction_bp = Blueprint("prediction", __name__)


def _load_active_dataset_context() -> tuple[Optional[pd.DataFrame], Optional[dict[str, Any]], Optional[str], Optional[Path], Optional[tuple[Any, int]]]:
    """Load the cleaned dataset, company context, fingerprint, and isolated model_dir."""
    state = load_state(current_app.config["STATE_FILE"])
    if not state or not state.get("stored_filename"):
        return None, None, None, None, (jsonify({"error": "No dataset uploaded yet. Complete Step 1 first."}), 404)

    processed_filename = state.get("processed_filename")
    if not processed_filename:
        return (
            None,
            None,
            None,
            None,
            (jsonify({"error": "Dataset has not been preprocessed yet. Run preprocessing in Step 1 first."}), 400),
        )

    proc_path = resolve_safe_path(current_app.config["PROCESSED_FOLDER"], processed_filename)
    if not proc_path.exists():
        return None, None, None, None, (jsonify({"error": "Cleaned dataset file could not be found."}), 404)

    try:
        df = read_csv_file(proc_path)
    except ValueError as exc:
        return None, None, None, None, (jsonify({"error": str(exc)}), 400)

    dataset_id = state["dataset_id"]
    profile = load_company_profile(current_app.config["PROFILES_FOLDER"], dataset_id)
    company_name = (profile.get("company_name") if profile else None) or state.get("company_name") or state.get("company")
    ticker = (profile.get("ticker") if profile else None) or state.get("ticker") or state.get("symbol")

    ctx = {
        "dataset_id": dataset_id,
        "company_name": company_name,
        "ticker": ticker,
        "company_profile": profile,
    }
    fingerprint = compute_dataset_fingerprint(proc_path, dataset_id)
    model_dir = resolve_model_dir(current_app.config["MODELS_FOLDER"], dataset_id, company_name, ticker)
    return df, ctx, fingerprint, model_dir, None


def _validated_model_config(payload: dict[str, Any]) -> tuple[dict[str, Any], Optional[str]]:
    """Merge user configuration with defaults and validate parameter bounds."""
    cfg = dict(current_app.config["DEFAULT_MODEL_CONFIG"])

    try:
        if "lookback_window" in payload:
            cfg["lookback_window"] = int(payload["lookback_window"])
        if "epochs" in payload:
            cfg["epochs"] = int(payload["epochs"])
        if "batch_size" in payload:
            cfg["batch_size"] = int(payload["batch_size"])
        if "learning_rate" in payload:
            cfg["learning_rate"] = float(payload["learning_rate"])
        if "forecast_horizon" in payload:
            cfg["forecast_horizon"] = int(payload["forecast_horizon"])
        if "lstm_units_1" in payload:
            cfg["lstm_units_1"] = int(payload["lstm_units_1"])
        if "lstm_units_2" in payload:
            cfg["lstm_units_2"] = int(payload["lstm_units_2"])
        if "dense_units" in payload:
            cfg["dense_units"] = int(payload["dense_units"])
        if "dropout_rate" in payload:
            cfg["dropout_rate"] = float(payload["dropout_rate"])
        if "loss" in payload:
            cfg["loss"] = str(payload["loss"]).strip().lower()
    except (TypeError, ValueError):
        return cfg, "Invalid numeric parameter in model configuration."

    if not (5 <= cfg["lookback_window"] <= 250):
        return cfg, "lookback_window must be between 5 and 250."
    if not (1 <= cfg["epochs"] <= 300):
        return cfg, "epochs must be between 1 and 300."
    if not (4 <= cfg["batch_size"] <= 256):
        return cfg, "batch_size must be between 4 and 256."
    if not (1e-6 <= cfg["learning_rate"] <= 0.1):
        return cfg, "learning_rate must be between 1e-6 and 0.1."
    if not (1 <= cfg["forecast_horizon"] <= 60):
        return cfg, "forecast_horizon must be between 1 and 60 trading days."
    if not (0.0 <= cfg["dropout_rate"] < 0.8):
        return cfg, "dropout_rate must be in [0.0, 0.8)."
    if cfg["loss"] not in {"huber", "mse"}:
        return cfg, "loss must be 'huber' or 'mse'."

    return cfg, None


@prediction_bp.route("/model/config", methods=["GET"])
def get_model_config():
    """Return default or active trained model configuration, artifact validity, and dataset feasibility."""
    defaults = dict(current_app.config["DEFAULT_MODEL_CONFIG"])
    df, ctx, active_fp, model_dir, err = _load_active_dataset_context()

    metadata = load_model_metadata(model_dir) if model_dir else None
    artifacts_ready = bool(metadata and active_fp and metadata.get("dataset_fingerprint") == active_fp)

    requested_lb = request.args.get("lookback_window", type=int)
    active_lb = requested_lb or (metadata.get("lookback_window") if artifacts_ready else defaults["lookback_window"])
    feasibility = (
        validate_training_feasibility(
            df,
            lookback=active_lb,
            train_ratio=float(defaults["train_ratio"]),
            val_ratio=float(defaults["val_ratio"]),
        )
        if df is not None
        else None
    )

    return jsonify(
        {
            "defaults": defaults,
            "artifacts_ready": artifacts_ready,
            "active_dataset_available": err is None,
            "company_name": ctx["company_name"] if ctx else None,
            "ticker": ctx["ticker"] if ctx else None,
            "dataset_id": ctx["dataset_id"] if ctx else None,
            "model_version": metadata.get("model_version") if artifacts_ready else None,
            "trained_model_config": metadata.get("hyperparameters") if artifacts_ready else None,
            "lookback_window": active_lb,
            "features": (
                metadata.get("features")
                if artifacts_ready
                else (feasibility["active_features"] if feasibility else defaults["features"])
            ),
            "dataset_feasibility": feasibility,
        }
    )


@prediction_bp.route("/model/train", methods=["POST"])
def train_lstm_model():
    """Start background LSTM training on the active cleaned dataset."""
    if is_training_running():
        return jsonify({"error": "A training job is already running."}), 409

    df, ctx, fingerprint, model_dir, err = _load_active_dataset_context()
    if err:
        return err

    payload = request.get_json(silent=True) or {}
    cfg, cfg_err = _validated_model_config(payload)
    if cfg_err:
        return jsonify({"error": cfg_err}), 400

    try:
        status = start_training_job(
            df=df,
            config=cfg,
            model_dir=model_dir,
            dataset_id=ctx["dataset_id"],
            dataset_fingerprint=fingerprint,
            company_name=ctx["company_name"],
            ticker=ctx["ticker"],
            company_profile=ctx["company_profile"],
        )
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409
    except ValueError as exc:
        feasibility = validate_training_feasibility(
            df,
            lookback=cfg["lookback_window"],
            train_ratio=float(cfg["train_ratio"]),
            val_ratio=float(cfg["val_ratio"]),
        )
        return jsonify({"error": str(exc), "validation_details": feasibility}), 400

    return jsonify({"message": "LSTM training started in background.", "training": status}), 202


@prediction_bp.route("/model/status", methods=["GET"])
def model_training_status():
    """Return live training job status and artifact readiness for the active dataset."""
    status = get_training_status()
    _, ctx, active_fp, model_dir, _ = _load_active_dataset_context()
    metadata = load_model_metadata(model_dir) if model_dir else None
    artifacts_ready = bool(metadata and active_fp and metadata.get("dataset_fingerprint") == active_fp)

    return jsonify(
        {
            "training": status,
            "artifacts_ready": artifacts_ready,
            "company_name": ctx["company_name"] if ctx else None,
            "ticker": ctx["ticker"] if ctx else None,
            "model_version": metadata.get("model_version") if artifacts_ready else None,
            "trained_at": metadata.get("trained_at") if artifacts_ready else None,
        }
    )


@prediction_bp.route("/model/training-history", methods=["GET"])
def get_training_history():
    """Return epoch-by-epoch loss/MAE training history."""
    status = get_training_status()
    if status["status"] == "running" or status["history"]:
        return jsonify(
            {
                "status": status["status"],
                "history": status["history"],
                "duration_seconds": status["duration_seconds"],
            }
        )

    _, _, _, model_dir, _ = _load_active_dataset_context()
    metadata = load_model_metadata(model_dir) if model_dir else None
    if not metadata:
        return jsonify({"error": "No training history available yet."}), 404

    return jsonify(
        {
            "status": "completed",
            "history": metadata.get("training_history", []),
            "duration_seconds": metadata.get("duration_seconds"),
        }
    )


@prediction_bp.route("/model/evaluation", methods=["GET"])
def get_model_evaluation():
    """Return test-set evaluation metrics, baseline comparison, and feature contribution."""
    _, ctx, active_fp, model_dir, err = _load_active_dataset_context()
    if err:
        return err

    metadata = load_model_metadata(model_dir)
    if not metadata:
        return jsonify({"error": "No trained model found for this dataset. Train the LSTM model first."}), 404

    if metadata.get("dataset_fingerprint") != active_fp:
        return jsonify({"error": "Trained model is outdated for the current dataset. Please retrain."}), 409

    return jsonify(
        {
            "dataset_id": metadata["dataset_id"],
            "company_name": metadata.get("company_name"),
            "ticker": metadata.get("ticker"),
            "model_version": metadata.get("model_version"),
            "metrics": metadata["evaluation_metrics"],
            "baseline_comparison": metadata.get("baseline_comparison"),
            "feature_importance": metadata.get("feature_importance"),
            "technical_indicators_tail": metadata.get("technical_indicators_tail"),
            "split_info": metadata["split_info"],
            "test_predictions": metadata["test_predictions"],
            "trained_at": metadata["trained_at"],
            "hyperparameters": metadata["hyperparameters"],
            "scaling_documentation": metadata.get("scaling_documentation"),
        }
    )


@prediction_bp.route("/prediction/test", methods=["POST"])
def predict_test_set():
    """Run inference on the held-out chronological test split."""
    df, ctx, active_fp, model_dir, err = _load_active_dataset_context()
    if err:
        return err

    try:
        result = run_test_prediction(
            df,
            model_dir,
            dataset_fingerprint=active_fp,
            expected_company=ctx["company_name"],
            expected_ticker=ctx["ticker"],
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409

    return jsonify(result)


@prediction_bp.route("/prediction/forecast", methods=["POST"])
def forecast_future_prices():
    """Generate recursive multi-step future trading-day closing price forecasts."""
    df, ctx, active_fp, model_dir, err = _load_active_dataset_context()
    if err:
        return err

    payload = request.get_json(silent=True) or {}
    try:
        horizon = int(payload.get("horizon", current_app.config["DEFAULT_MODEL_CONFIG"]["forecast_horizon"]))
    except (TypeError, ValueError):
        return jsonify({"error": "horizon must be an integer between 1 and 60."}), 400

    try:
        result = run_future_forecast(
            df=df,
            model_dir=model_dir,
            dataset_fingerprint=active_fp,
            horizon=horizon,
            expected_company=ctx["company_name"],
            expected_ticker=ctx["ticker"],
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


@prediction_bp.route("/prediction/history", methods=["GET"])
def get_prediction_history():
    """Return past future-forecast runs for the active company dataset."""
    _, _, _, model_dir, _ = _load_active_dataset_context()
    history = load_prediction_history(model_dir) if model_dir else []
    return jsonify({"history": history})
