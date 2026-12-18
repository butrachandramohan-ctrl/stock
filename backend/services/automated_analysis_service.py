"""Automated concurrent orchestrator for Pipeline A (LSTM), Pipeline B (Gemini), and Combined Reports."""

import gc
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from services.analysis_db import upsert_analysis_record
from services.cloudinary_service import (
    is_cloudinary_configured,
    upload_chart_bytes,
    upload_report_file,
)

from services.company_profile_service import load_company_profile
from services.company_research_service import run_company_research, verify_research_identity
from services.csv_service import apply_column_mapping, read_csv_file
from services.evaluation_service import (
    compare_with_baselines,
    compute_permutation_importance,
    evaluate_predictions,
)
from services.hybrid_prediction_service import run_hybrid_prediction
from services.intelligence_analysis_service import generate_intelligence_report
from services.lstm_model import build_lstm_model, set_reproducible_seeds
from services.model_storage import (
    MODEL_FILENAME,
    compute_dataset_fingerprint,
    load_model_and_scaler,
    resolve_model_dir,
    save_model_artifacts,
)
from services.model_training import MODEL_VERSION
from services.pdf_report_service import (
    generate_combined_report_files,
    generate_lstm_report_files,
    generate_research_report_files,
)
from services.preprocessing_service import compute_dataset_summary, preprocess_dataset
from services.prediction_service import run_future_forecast, run_test_prediction
from services.report_storage import (
    find_analysis_dir_by_id,
    get_analysis_dir,
    sanitize_company_dir,
    save_analysis_state,
)
from services.sequence_generator import inverse_transform_close, prepare_chronological_splits
from services.validation_service import validate_dataset
from utils.file_utils import load_state, resolve_safe_path, save_state

_analysis_locks: dict[str, threading.Lock] = {}
_active_runs: set[str] = set()
_run_db_paths: dict[str, Path] = {}
_global_lock = threading.Lock()
_logger = logging.getLogger(__name__)


def _resolve_db_path(app_config: Mapping[str, Any]) -> Path:
    return Path(
        app_config.get("ANALYSIS_DB_PATH")
        or (Path(app_config["PROCESSED_FOLDER"]) / "analysis_history.db")
    )


def _persist_state(
    analysis_dir: Path,
    state: dict[str, Any],
    app_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Persist analysis state to both local JSON file and SQLite database."""
    save_analysis_state(analysis_dir, state)
    analysis_id = state.get("analysis_id")
    db_path = _resolve_db_path(app_config) if app_config is not None else _run_db_paths.get(analysis_id or "")
    if db_path is not None:
        upsert_analysis_record(db_path, state)


def is_analysis_active(analysis_id: str) -> bool:
    """Return True if an orchestrator thread is currently executing for analysis_id."""
    with _global_lock:
        return analysis_id in _active_runs


def _calc_overall_progress(state: dict[str, Any]) -> int:
    pipes = state.get("pipelines") or {}
    if not pipes:
        return 0
    vals = [int((pipes.get(k) or {}).get("progress_percent") or 0) for k in ("lstm", "research", "combined")]
    return round(sum(vals) / len(vals))


def _touch_state(state: dict[str, Any], current_stage: Optional[str] = None) -> None:
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    if current_stage is not None:
        state["current_stage"] = current_stage
    state["progress_percent"] = _calc_overall_progress(state)


def _upload_report_artifacts(
    analysis_dir: Path,
    state: dict[str, Any],
    report_type: str,
    pdf_path: Path,
    json_path: Path,
    app_config: Mapping[str, Any],
) -> tuple[dict[str, Any], Optional[str]]:
    """Upload generated PDF, JSON, and chart PNGs to Cloudinary and return metadata."""
    if not is_cloudinary_configured(app_config):
        return {}, None

    analysis_id = state["analysis_id"]
    company = state.get("company")
    ticker = state.get("ticker")
    analysis_status = state.get("overall_status")
    uploaded: dict[str, Any] = {}
    errors: list[str] = []

    for fmt, path in (("pdf", pdf_path), ("json", json_path)):
        try:
            meta = upload_report_file(
                file_path=path,
                analysis_id=analysis_id,
                report_type=report_type,
                fmt=fmt,
                app_config=app_config,
            )
            uploaded[fmt] = meta
            state.setdefault("cloudinary_assets", []).append(
                {
                    "analysis_id": analysis_id,
                    "company": company,
                    "ticker": ticker,
                    "analysis_status": analysis_status,
                    "report_type": report_type,
                    **meta,
                }
            )
        except Exception as exc:
            _logger.warning("Cloudinary %s/%s upload failed for %s: %s", report_type, fmt, analysis_id, exc)
            errors.append(f"{fmt}: {exc}")

    if report_type == "lstm":
        charts_dir = analysis_dir / "charts"
        if charts_dir.exists():
            chart_uploads: dict[str, Any] = {}
            for chart_file in sorted(charts_dir.glob("*.png")):
                try:
                    c_meta = upload_chart_bytes(
                        image_bytes=chart_file.read_bytes(),
                        analysis_id=analysis_id,
                        chart_name=chart_file.stem,
                        app_config=app_config,
                    )
                    chart_uploads[chart_file.stem] = c_meta
                    state.setdefault("cloudinary_assets", []).append(
                        {
                            "analysis_id": analysis_id,
                            "company": company,
                            "ticker": ticker,
                            "analysis_status": analysis_status,
                            "report_type": "chart",
                            "chart_name": chart_file.stem,
                            **c_meta,
                        }
                    )
                except Exception as exc:
                    _logger.warning("Cloudinary chart %s upload failed for %s: %s", chart_file.name, analysis_id, exc)
                    errors.append(f"chart/{chart_file.stem}: {exc}")
            if chart_uploads:
                uploaded["charts"] = chart_uploads

    return uploaded, ("; ".join(errors) if errors else None)


def _get_lock(analysis_id: str) -> threading.Lock:
    with _global_lock:
        if analysis_id not in _analysis_locks:
            _analysis_locks[analysis_id] = threading.Lock()
        return _analysis_locks[analysis_id]


def _make_steps(names: list[str]) -> dict[str, str]:
    return {n: "pending" for n in names}


def _calc_progress(steps: dict[str, str]) -> int:
    if not steps:
        return 0
    done = sum(1 for v in steps.values() if v == "completed")
    return int(round((done / len(steps)) * 100))


def _update_run(
    analysis_dir: Path,
    state: dict[str, Any],
    analysis_id: str,
    current_stage: Optional[str] = None,
    app_config: Optional[Mapping[str, Any]] = None,
) -> None:
    with _get_lock(analysis_id):
        _touch_state(state, current_stage=current_stage)
        _persist_state(analysis_dir, state, app_config)


def start_automated_analysis(
    app_config: dict[str, Any],
    company: Optional[str] = None,
    ticker: Optional[str] = None,
    forecast_horizon: int = 7,
    model_config_overrides: Optional[dict[str, Any]] = None,
    force_retrain: bool = False,
    force_refresh_research: bool = False,
) -> dict[str, Any]:
    """Create a new analysis run and launch Pipeline A (LSTM) + Pipeline B (Gemini) concurrently."""
    dataset_state = load_state(app_config["STATE_FILE"])
    if not dataset_state or not dataset_state.get("stored_filename"):
        raise FileNotFoundError("No dataset uploaded yet. Please upload a CSV dataset first.")

    dataset_id = dataset_state.get("dataset_id")
    profile = load_company_profile(app_config["PROFILES_FOLDER"], dataset_id) if dataset_id else None
    if not profile:
        raise ValueError("Company profile is required before starting analysis. Please complete the Company Information form.")

    resolved_company = (company or profile["company_name"]).strip()
    resolved_ticker = (ticker or profile["ticker"]).strip().upper()
    if resolved_company != profile["company_name"] or resolved_ticker != profile["ticker"]:
        raise ValueError(
            f"Company profile mismatch: dataset '{dataset_id}' is registered to '{profile['company_name']} ({profile['ticker']})'."
        )

    analysis_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
    analysis_dir = get_analysis_dir(app_config["REPORTS_FOLDER"], resolved_company, analysis_id)
    now_iso = datetime.now(timezone.utc).isoformat()

    model_cfg = dict(app_config["DEFAULT_MODEL_CONFIG"])
    if model_config_overrides:
        for k in ("lookback_window", "epochs", "batch_size", "learning_rate"):
            if k in model_config_overrides and model_config_overrides[k] is not None:
                model_cfg[k] = model_config_overrides[k]
    model_cfg["forecast_horizon"] = int(forecast_horizon)

    state: dict[str, Any] = {
        "analysis_id": analysis_id,
        "company": resolved_company,
        "company_name": resolved_company,
        "company_id": sanitize_company_dir(resolved_company),
        "ticker": resolved_ticker,
        "company_profile": profile,
        "dataset_id": dataset_id,
        "dataset_filename": dataset_state.get("original_filename"),
        "forecast_horizon": int(forecast_horizon),
        "model_config": model_cfg,
        "created_at": now_iso,
        "updated_at": now_iso,
        "completed_at": None,
        "overall_status": "running",
        "current_stage": "initializing",
        "progress_percent": 0,
        "error": None,
        "pipelines": {
            "lstm": {
                "status": "running",
                "progress_percent": 0,
                "started_at": now_iso,
                "completed_at": None,
                "error": None,
                "steps": _make_steps(
                    [
                        "dataset_validation",
                        "data_preprocessing",
                        "model_training",
                        "model_evaluation",
                        "future_forecasting",
                        "report_generation",
                    ]
                ),
            },
            "research": {
                "status": "running",
                "progress_percent": 0,
                "started_at": now_iso,
                "completed_at": None,
                "error": None,
                "steps": _make_steps(
                    [
                        "company_research",
                        "financial_analysis",
                        "news_research",
                        "industry_analysis",
                        "raw_material_research",
                        "global_market_analysis",
                        "report_generation",
                    ]
                ),
            },
            "combined": {
                "status": "pending",
                "progress_percent": 0,
                "started_at": None,
                "completed_at": None,
                "error": None,
                "steps": _make_steps(
                    [
                        "collecting_lstm_results",
                        "collecting_market_intelligence",
                        "gemini_forecast_interpretation",
                        "hybrid_prediction",
                        "final_report_generation",
                    ]
                ),
            },
        },
        "outputs": {"lstm": None, "research": None, "hybrid": None, "combined": None},
        "reports": {
            "lstm": {"ready": False, "pdf": False, "json": False},
            "research": {"ready": False, "pdf": False, "json": False},
            "combined": {"ready": False, "pdf": False, "json": False},
        },
    }

    cfg_snapshot = dict(app_config)
    with _global_lock:
        _active_runs.add(analysis_id)
        _run_db_paths[analysis_id] = _resolve_db_path(cfg_snapshot)

    _update_run(analysis_dir, state, analysis_id, current_stage="initializing", app_config=cfg_snapshot)

    threading.Thread(
        target=_orchestrate_run,
        args=(analysis_dir, state, cfg_snapshot, True, True, force_retrain, force_refresh_research),
        daemon=True,
    ).start()

    return state


def retry_automated_analysis(
    app_config: dict[str, Any],
    analysis_id: str,
    target_pipeline: str = "failed",
) -> dict[str, Any]:
    """Retry failed pipeline(s) for an existing analysis run while preserving successful ones."""
    analysis_dir = find_analysis_dir_by_id(app_config["REPORTS_FOLDER"], analysis_id)
    if not analysis_dir:
        raise FileNotFoundError(f"Analysis '{analysis_id}' not found.")

    state_path = analysis_dir / "analysis_state.json"
    import json

    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    if state.get("overall_status") == "running":
        raise RuntimeError("Analysis is already running.")

    run_lstm = target_pipeline in ("all", "lstm") or (
        target_pipeline == "failed" and state["pipelines"]["lstm"]["status"] != "completed"
    )
    run_research = target_pipeline in ("all", "research") or (
        target_pipeline == "failed" and state["pipelines"]["research"]["status"] != "completed"
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    if run_lstm:
        state["pipelines"]["lstm"]["status"] = "running"
        state["pipelines"]["lstm"]["started_at"] = now_iso
        state["pipelines"]["lstm"]["completed_at"] = None
        state["pipelines"]["lstm"]["error"] = None
        state["pipelines"]["lstm"]["steps"] = _make_steps(list(state["pipelines"]["lstm"]["steps"].keys()))
        state["pipelines"]["lstm"]["progress_percent"] = 0

    if run_research:
        state["pipelines"]["research"]["status"] = "running"
        state["pipelines"]["research"]["started_at"] = now_iso
        state["pipelines"]["research"]["completed_at"] = None
        state["pipelines"]["research"]["error"] = None
        state["pipelines"]["research"]["steps"] = _make_steps(list(state["pipelines"]["research"]["steps"].keys()))
        state["pipelines"]["research"]["progress_percent"] = 0

    state["pipelines"]["combined"]["status"] = "pending"
    state["pipelines"]["combined"]["error"] = None
    state["pipelines"]["combined"]["steps"] = _make_steps(list(state["pipelines"]["combined"]["steps"].keys()))
    state["pipelines"]["combined"]["progress_percent"] = 0
    state["overall_status"] = "running"
    state["completed_at"] = None
    state["error"] = None

    cfg_snapshot = dict(app_config)
    with _global_lock:
        _active_runs.add(analysis_id)
        _run_db_paths[analysis_id] = _resolve_db_path(cfg_snapshot)

    _update_run(analysis_dir, state, analysis_id, current_stage="retrying", app_config=cfg_snapshot)

    threading.Thread(
        target=_orchestrate_run,
        args=(analysis_dir, state, cfg_snapshot, run_lstm, run_research, False, True),
        daemon=True,
    ).start()

    return state


def _orchestrate_run(
    analysis_dir: Path,
    state: dict[str, Any],
    app_config: dict[str, Any],
    run_lstm: bool,
    run_research: bool,
    force_retrain: bool,
    force_refresh_research: bool,
) -> None:
    """Run Pipeline A and Pipeline B concurrently, then Pipeline C if both succeeded."""
    analysis_id = state["analysis_id"]
    try:
        threads: list[threading.Thread] = []

        if run_lstm:
            t_a = threading.Thread(
                target=_run_pipeline_a_lstm,
                args=(analysis_dir, state, app_config, force_retrain),
                daemon=True,
            )
            threads.append(t_a)
            t_a.start()

        if run_research:
            t_b = threading.Thread(
                target=_run_pipeline_b_research,
                args=(analysis_dir, state, app_config, force_refresh_research),
                daemon=True,
            )
            threads.append(t_b)
            t_b.start()

        for t in threads:
            t.join()

        lstm_ok = state["pipelines"]["lstm"]["status"] == "completed"
        res_ok = state["pipelines"]["research"]["status"] == "completed"

        if lstm_ok and res_ok:
            _run_pipeline_c_combined(analysis_dir, state, app_config)

        # Finalize overall status
        comb_ok = state["pipelines"]["combined"]["status"] == "completed"
        with _get_lock(analysis_id):
            now_iso = datetime.now(timezone.utc).isoformat()
            if lstm_ok and res_ok and comb_ok:
                state["overall_status"] = "completed"
                stage = "completed"
            elif lstm_ok or res_ok:
                state["overall_status"] = "partial_failure"
                stage = "partial_failure"
            else:
                state["overall_status"] = "failed"
                stage = "failed"
            state["completed_at"] = now_iso
            errors = [
                f"{k}: {p.get('error')}"
                for k, p in (state.get("pipelines") or {}).items()
                if p.get("error")
            ]
            state["error"] = "; ".join(errors) if errors else None
            _touch_state(state, current_stage=stage)
            _persist_state(analysis_dir, state, app_config)
    except Exception as exc:
        _logger.exception("Orchestrator crashed for analysis '%s': %s", analysis_id, exc)
        with _get_lock(analysis_id):
            now_iso = datetime.now(timezone.utc).isoformat()
            for p in (state.get("pipelines") or {}).values():
                if p.get("status") in {"running", "pending"}:
                    p["status"] = "failed"
                    p["error"] = p.get("error") or str(exc)
                    p["completed_at"] = now_iso
            state["overall_status"] = "failed"
            state["completed_at"] = now_iso
            state["error"] = str(exc)
            _touch_state(state, current_stage="failed")
            _persist_state(analysis_dir, state, app_config)
    finally:
        with _global_lock:
            _active_runs.discard(analysis_id)
            _run_db_paths.pop(analysis_id, None)
        try:
            import tensorflow as tf
            tf.keras.backend.clear_session()
        except Exception:
            pass
        gc.collect()


def _set_step(analysis_dir: Path, state: dict[str, Any], pipeline_key: str, step_name: str, status: str) -> None:
    analysis_id = state["analysis_id"]
    with _get_lock(analysis_id):
        p = state["pipelines"][pipeline_key]
        p["steps"][step_name] = status
        p["progress_percent"] = _calc_progress(p["steps"])
        _touch_state(state, current_stage=f"{pipeline_key}.{step_name}")
        _persist_state(analysis_dir, state)


def _run_pipeline_a_lstm(
    analysis_dir: Path,
    state: dict[str, Any],
    app_config: dict[str, Any],
    force_retrain: bool,
) -> None:
    """Execute Pipeline A: Validate, Preprocess, Train/Load LSTM, Evaluate, Forecast, Generate Report 1."""
    analysis_id = state["analysis_id"]
    try:
        ds_state = load_state(app_config["STATE_FILE"])
        raw_path = resolve_safe_path(app_config["UPLOAD_FOLDER"], ds_state["stored_filename"])
        raw_df = read_csv_file(raw_path)
        mapping = ds_state.get("column_mapping") or {}
        mapped_df = apply_column_mapping(raw_df, mapping) if mapping else raw_df

        # Step 1: Validation
        _set_step(analysis_dir, state, "lstm", "dataset_validation", "running")
        val_report = validate_dataset(mapped_df)
        if val_report.get("status") == "failed":
            raise ValueError("Dataset validation failed.")
        _set_step(analysis_dir, state, "lstm", "dataset_validation", "completed")

        # Step 2: Preprocessing (use existing cleaned dataset if already preprocessed, else preprocess now)
        _set_step(analysis_dir, state, "lstm", "data_preprocessing", "running")
        if ds_state.get("processed_filename"):
            proc_path = resolve_safe_path(app_config["PROCESSED_FOLDER"], ds_state["processed_filename"])
            cleaned_df = read_csv_file(proc_path)
            prep_report = ds_state.get("preprocessing_report") or {}
        else:
            cleaned_df, prep_report = preprocess_dataset(mapped_df, missing_method="ffill", remove_duplicates=True, sort_ascending=True)
            proc_filename = f"cleaned_{ds_state['dataset_id']}.csv"
            proc_path = resolve_safe_path(app_config["PROCESSED_FOLDER"], proc_filename)
            app_config["PROCESSED_FOLDER"].mkdir(parents=True, exist_ok=True)
            cleaned_df.to_csv(proc_path, index=False)
            ds_state["processed_filename"] = proc_filename
            ds_state["preprocessing_report"] = prep_report
            ds_state["status"] = "processed"
            save_state(app_config["STATE_FILE"], ds_state)

        ds_summary = compute_dataset_summary(cleaned_df, val_report)
        fingerprint = compute_dataset_fingerprint(proc_path, ds_state["dataset_id"])
        _set_step(analysis_dir, state, "lstm", "data_preprocessing", "completed")

        # Step 3: Train or load company-scoped LSTM model
        _set_step(analysis_dir, state, "lstm", "model_training", "running")
        model_dir = resolve_model_dir(
            app_config["MODELS_FOLDER"],
            ds_state["dataset_id"],
            state.get("company_name", state["company"]),
            state.get("ticker", ""),
        )
        model_cfg = state["model_config"]
        loaded_existing = False
        if not force_retrain:
            try:
                _, _, existing_meta = load_model_and_scaler(
                    model_dir,
                    expected_fingerprint=fingerprint,
                    expected_company=state.get("company_name", state["company"]),
                    expected_ticker=state.get("ticker", ""),
                )
                if int(existing_meta.get("lookback_window", 0)) == int(model_cfg["lookback_window"]):
                    loaded_existing = True
            except (FileNotFoundError, ValueError):
                loaded_existing = False

        if not loaded_existing:
            from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

            set_reproducible_seeds(int(model_cfg.get("random_seed", 42)))
            prepared = prepare_chronological_splits(
                df=cleaned_df,
                features=model_cfg["features"],
                target=model_cfg["target_column"],
                train_ratio=float(model_cfg["train_ratio"]),
                val_ratio=float(model_cfg["val_ratio"]),
                lookback=int(model_cfg["lookback_window"]),
            )
            model_dir.mkdir(parents=True, exist_ok=True)
            model = build_lstm_model(int(prepared["lookback"]), len(prepared["features"]), model_cfg)
            callbacks = [
                EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                ModelCheckpoint(filepath=str(model_dir / MODEL_FILENAME), monitor="val_loss", save_best_only=True),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
            ]
            hist = model.fit(
                prepared["X_train"],
                prepared["y_train"],
                validation_data=(prepared["X_val"], prepared["y_val"]),
                epochs=int(model_cfg["epochs"]),
                batch_size=int(model_cfg["batch_size"]),
                shuffle=False,
                verbose=0,
                callbacks=callbacks,
            )
            scaled_preds = model.predict(prepared["X_test"], verbose=0).reshape(-1)
            pred_prices = inverse_transform_close(scaled_preds, prepared["scaler"], len(prepared["features"]), prepared["target_idx"])
            eval_res = evaluate_predictions(prepared["actual_test_prices"], pred_prices)
            baselines = compare_with_baselines(
                prepared["actual_test_prices"],
                pred_prices,
                prepared["test_prev_close"],
                prepared["test_prev_sma20"],
            )
            feat_imp = compute_permutation_importance(
                model,
                prepared["X_test"],
                prepared["y_test"],
                prepared["features"],
                seed=int(model_cfg.get("random_seed", 42)),
            )
            metadata = {
                "model_version": MODEL_VERSION,
                "company_name": state.get("company_name", state["company"]),
                "ticker": state.get("ticker", ""),
                "company_profile": state.get("company_profile"),
                "dataset_id": ds_state["dataset_id"],
                "dataset_fingerprint": fingerprint,
                "features": prepared["features"],
                "target_column": prepared["target_column"],
                "target_idx": prepared["target_idx"],
                "lookback_window": int(prepared["lookback"]),
                "hyperparameters": model_cfg,
                "split_config": {"train_ratio": model_cfg["train_ratio"], "val_ratio": model_cfg["val_ratio"]},
                "split_info": prepared["split_info"],
                "recursive_feature_stats": {
                    "avg_upper_wick_ratio": prepared["avg_upper_wick_ratio"],
                    "avg_lower_wick_ratio": prepared["avg_lower_wick_ratio"],
                },
                "training_history": [{"epoch": i + 1, "loss": float(l)} for i, l in enumerate(hist.history.get("loss", []))],
                "evaluation_metrics": eval_res["metrics"],
                "baseline_comparison": baselines,
                "feature_importance": feat_imp,
                "technical_indicators_tail": prepared["technical_indicators_tail"],
                "test_predictions": {
                    "dates": prepared["dates_test"],
                    "actual_prices": [round(float(v), 2) for v in prepared["actual_test_prices"]],
                    "predicted_prices": [round(float(v), 2) for v in pred_prices],
                    "errors": eval_res["errors"],
                },
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }
            save_model_artifacts(model_dir, scaler=prepared["scaler"], metadata=metadata, model=model)
        _set_step(analysis_dir, state, "lstm", "model_training", "completed")

        # Step 4: Evaluation
        _set_step(analysis_dir, state, "lstm", "model_evaluation", "running")
        test_pred_res = run_test_prediction(
            cleaned_df,
            model_dir,
            dataset_fingerprint=fingerprint,
            expected_company=state.get("company_name", state["company"]),
            expected_ticker=state.get("ticker", ""),
        )
        _set_step(analysis_dir, state, "lstm", "model_evaluation", "completed")

        # Step 5: Future Forecasting
        _set_step(analysis_dir, state, "lstm", "future_forecasting", "running")
        forecast_res = run_future_forecast(
            cleaned_df,
            model_dir,
            dataset_fingerprint=fingerprint,
            horizon=int(state["forecast_horizon"]),
            expected_company=state.get("company_name", state["company"]),
            expected_ticker=state.get("ticker", ""),
        )
        _set_step(analysis_dir, state, "lstm", "future_forecasting", "completed")

        # Step 6: Report 1 Generation
        _set_step(analysis_dir, state, "lstm", "report_generation", "running")
        report_payload = {
            "analysis_id": analysis_id,
            "company": state["company"],
            "company_name": state.get("company_name", state["company"]),
            "ticker": state.get("ticker", ""),
            "exchange": (state.get("company_profile") or {}).get("exchange", ""),
            "industry": (state.get("company_profile") or {}).get("industry", ""),
            "dataset_id": state.get("dataset_id"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset_filename": state["dataset_filename"],
            "dataset_summary": ds_summary,
            "preprocessing_summary": f"Method={prep_report.get('missing_method', 'ffill')}, sorted chronologically, MinMaxScaler fitted on training split only.",
            "model_config": model_cfg,
            "evaluation_metrics": test_pred_res["metrics"],
            "test_predictions": {
                "dates": test_pred_res["dates"],
                "actual_prices": test_pred_res["actual_prices"],
                "predicted_prices": test_pred_res["predicted_prices"],
                "errors": test_pred_res["errors"],
            },
            "future_forecast": forecast_res,
            "limitations": [
                "LSTM predictions rely solely on historical OHLCV patterns and do not incorporate breaking news or macro shocks.",
                "Recursive multi-step forecasts accumulate uncertainty over longer horizons.",
            ],
            "conclusion": (
                f"LSTM evaluated on {test_pred_res['metrics']['test_samples']} unseen test days "
                f"(MAE ₹{test_pred_res['metrics']['mae']}, RMSE ₹{test_pred_res['metrics']['rmse']})."
            ),
        }
        pdf_path, json_path = generate_lstm_report_files(analysis_dir, report_payload)

        with _get_lock(analysis_id):
            cloud_meta, cloud_err = _upload_report_artifacts(
                analysis_dir, state, "lstm", pdf_path, json_path, app_config
            )
            state["outputs"]["lstm"] = report_payload
            state["reports"]["lstm"] = {
                "ready": True,
                "pdf": True,
                "json": True,
                **({"cloudinary": cloud_meta} if cloud_meta else {}),
                **({"cloudinary_error": cloud_err} if cloud_err else {}),
            }
            state["pipelines"]["lstm"]["steps"]["report_generation"] = "completed"
            state["pipelines"]["lstm"]["progress_percent"] = 100
            state["pipelines"]["lstm"]["status"] = "completed"
            state["pipelines"]["lstm"]["completed_at"] = datetime.now(timezone.utc).isoformat()
            _touch_state(state)
            _persist_state(analysis_dir, state, app_config)

    except Exception as exc:
        with _get_lock(analysis_id):
            state["pipelines"]["lstm"]["status"] = "failed"
            state["pipelines"]["lstm"]["error"] = str(exc)
            state["pipelines"]["lstm"]["completed_at"] = datetime.now(timezone.utc).isoformat()
            _touch_state(state)
            _persist_state(analysis_dir, state, app_config)


def _run_pipeline_b_research(
    analysis_dir: Path,
    state: dict[str, Any],
    app_config: dict[str, Any],
    force_refresh: bool,
) -> None:
    """Execute Pipeline B: Grounded Gemini Company & Industry Research + Report 2."""
    analysis_id = state["analysis_id"]
    try:
        _set_step(analysis_dir, state, "research", "company_research", "running")
        profile = state.get("company_profile") or {
            "company_name": state.get("company_name", state["company"]),
            "ticker": state.get("ticker", ""),
        }
        research = run_company_research(
            intelligence_folder=app_config["INTELLIGENCE_FOLDER"],
            company_profile=profile,
            dataset_id=state.get("dataset_id") or "no_dataset",
            analysis_id=analysis_id,
            ttl_minutes=app_config["INTELLIGENCE_CACHE_TTL_MINUTES"],
            force_refresh=force_refresh,
        )
        verify_research_identity(
            research,
            company_name=profile["company_name"],
            ticker=profile["ticker"],
            dataset_id=state.get("dataset_id") or "no_dataset",
            analysis_id=analysis_id,
        )
        research_steps = [
            "company_research",
            "financial_analysis",
            "news_research",
            "industry_analysis",
            "raw_material_research",
            "global_market_analysis",
        ]
        for s in research_steps:
            _set_step(analysis_dir, state, "research", s, "completed")

        _set_step(analysis_dir, state, "research", "report_generation", "running")
        research_report_payload = {**research, "analysis_id": analysis_id}
        pdf_path, json_path = generate_research_report_files(analysis_dir, research_report_payload)

        with _get_lock(analysis_id):
            cloud_meta, cloud_err = _upload_report_artifacts(
                analysis_dir, state, "research", pdf_path, json_path, app_config
            )
            state["outputs"]["research"] = research_report_payload
            state["reports"]["research"] = {
                "ready": True,
                "pdf": True,
                "json": True,
                **({"cloudinary": cloud_meta} if cloud_meta else {}),
                **({"cloudinary_error": cloud_err} if cloud_err else {}),
            }
            state["pipelines"]["research"]["steps"]["report_generation"] = "completed"
            state["pipelines"]["research"]["progress_percent"] = 100
            state["pipelines"]["research"]["status"] = "completed"
            state["pipelines"]["research"]["completed_at"] = datetime.now(timezone.utc).isoformat()
            _touch_state(state)
            _persist_state(analysis_dir, state, app_config)

    except Exception as exc:
        with _get_lock(analysis_id):
            state["pipelines"]["research"]["status"] = "failed"
            state["pipelines"]["research"]["error"] = str(exc)
            state["pipelines"]["research"]["completed_at"] = datetime.now(timezone.utc).isoformat()
            _touch_state(state)
            _persist_state(analysis_dir, state, app_config)


def _run_pipeline_c_combined(
    analysis_dir: Path,
    state: dict[str, Any],
    app_config: dict[str, Any],
) -> None:
    """Execute Pipeline C: Synthesize LSTM + Research into Report 3."""
    analysis_id = state["analysis_id"]
    try:
        with _get_lock(analysis_id):
            state["pipelines"]["combined"]["status"] = "running"
            state["pipelines"]["combined"]["started_at"] = datetime.now(timezone.utc).isoformat()
            _touch_state(state)
            _persist_state(analysis_dir, state, app_config)

        _set_step(analysis_dir, state, "combined", "collecting_lstm_results", "completed")
        _set_step(analysis_dir, state, "combined", "collecting_market_intelligence", "completed")
        _set_step(analysis_dir, state, "combined", "gemini_forecast_interpretation", "running")

        research_data = state["outputs"]["research"]
        combined_report = generate_intelligence_report(
            research=research_data,
            state_file=app_config["STATE_FILE"],
            processed_folder=app_config["PROCESSED_FOLDER"],
            models_folder=app_config["MODELS_FOLDER"],
            intelligence_folder=app_config["INTELLIGENCE_FOLDER"],
            company_name=state.get("company_name", state["company"]),
            ticker=state.get("ticker", ""),
            dataset_id=state.get("dataset_id") or "no_dataset",
            analysis_id=analysis_id,
        )
        combined_report["analysis_id"] = analysis_id
        _set_step(analysis_dir, state, "combined", "gemini_forecast_interpretation", "completed")

        _set_step(analysis_dir, state, "combined", "hybrid_prediction", "running")
        lstm_out = state["outputs"].get("lstm") or {}
        hybrid_result = run_hybrid_prediction(
            company_name=state.get("company_name", state["company"]),
            ticker=state.get("ticker", ""),
            test_predictions=lstm_out.get("test_predictions"),
            lstm_forecast=lstm_out.get("future_forecast"),
            research=research_data,
            intelligence_report=combined_report,
            use_gemini_scoring=True,
        )
        combined_report["hybrid_prediction"] = hybrid_result
        combined_report["structured_signals"] = hybrid_result.get("structured_signals")
        _set_step(analysis_dir, state, "combined", "hybrid_prediction", "completed")

        _set_step(analysis_dir, state, "combined", "final_report_generation", "running")
        pdf_path, json_path = generate_combined_report_files(analysis_dir, combined_report)

        with _get_lock(analysis_id):
            cloud_meta, cloud_err = _upload_report_artifacts(
                analysis_dir, state, "combined", pdf_path, json_path, app_config
            )
            state["outputs"]["hybrid"] = hybrid_result
            state["outputs"]["combined"] = combined_report
            state["reports"]["combined"] = {
                "ready": True,
                "pdf": True,
                "json": True,
                **({"cloudinary": cloud_meta} if cloud_meta else {}),
                **({"cloudinary_error": cloud_err} if cloud_err else {}),
            }
            state["pipelines"]["combined"]["steps"]["final_report_generation"] = "completed"
            state["pipelines"]["combined"]["progress_percent"] = 100
            state["pipelines"]["combined"]["status"] = "completed"
            state["pipelines"]["combined"]["completed_at"] = datetime.now(timezone.utc).isoformat()
            _touch_state(state)
            _persist_state(analysis_dir, state, app_config)

    except Exception as exc:
        with _get_lock(analysis_id):
            state["pipelines"]["combined"]["status"] = "failed"
            state["pipelines"]["combined"]["error"] = str(exc)
            state["pipelines"]["combined"]["completed_at"] = datetime.now(timezone.utc).isoformat()
            _touch_state(state)
            _persist_state(analysis_dir, state, app_config)
