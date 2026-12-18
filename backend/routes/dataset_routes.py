"""Dataset validation, preprocessing, summary, preview, and chart routes."""

from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
from flask import Blueprint, current_app, jsonify, request, send_file

from services.csv_service import (
    REQUIRED_COLUMNS,
    apply_column_mapping,
    dataframe_to_records,
    identify_columns,
    read_csv_file,
)
from services.preprocessing_service import (
    VALID_MISSING_METHODS,
    build_chart_data,
    compute_dataset_summary,
    preprocess_dataset,
)
from services.validation_service import validate_dataset
from utils.file_utils import load_state, resolve_safe_path, save_state

dataset_bp = Blueprint("dataset", __name__)


def _load_active_state() -> tuple[Optional[dict[str, Any]], Optional[tuple[Any, int]]]:
    """Load current dataset state or return a 404 tuple."""
    state = load_state(current_app.config["STATE_FILE"])
    if not state or not state.get("stored_filename"):
        return None, (jsonify({"error": "No dataset has been uploaded yet.", "has_dataset": False}), 404)
    return state, None


def _load_dataframe(state: dict[str, Any], prefer_processed: bool = True) -> tuple[pd.DataFrame, str]:
    """Load either the processed CSV or mapped raw CSV without exposing paths."""
    if prefer_processed and state.get("processed_filename"):
        proc_path = resolve_safe_path(current_app.config["PROCESSED_FOLDER"], state["processed_filename"])
        if proc_path.exists():
            return read_csv_file(proc_path), "processed"

    raw_path = resolve_safe_path(current_app.config["UPLOAD_FOLDER"], state["stored_filename"])
    raw_df = read_csv_file(raw_path)
    mapping = state.get("column_mapping") or {}
    if all(col in mapping for col in REQUIRED_COLUMNS):
        return apply_column_mapping(raw_df, mapping), "raw"
    return raw_df, "raw_unmapped"


@dataset_bp.route("/dataset/validate", methods=["POST"])
def validate_active_dataset():
    """Validate the uploaded dataset, optionally applying a user-provided column mapping."""
    state, err = _load_active_state()
    if err:
        return err

    payload = request.get_json(silent=True) or {}
    raw_path = resolve_safe_path(current_app.config["UPLOAD_FOLDER"], state["stored_filename"])

    try:
        raw_df = read_csv_file(raw_path)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    user_mapping = payload.get("column_mapping")
    if user_mapping is not None:
        if not isinstance(user_mapping, dict):
            return jsonify({"error": "column_mapping must be an object mapping target fields to CSV columns."}), 400
        detection = identify_columns(list(raw_df.columns), user_mapping=user_mapping)
        if detection["needs_user_mapping"]:
            return (
                jsonify(
                    {
                        "error": "Invalid or incomplete column mapping.",
                        "mapping_errors": detection.get("mapping_errors", []),
                        "column_detection": detection,
                    }
                ),
                400,
            )
        state["column_detection"] = detection
        state["column_mapping"] = detection["mapping"]
        # Reset stale processed output if mapping changed
        state["processed_filename"] = None
        state["processed_at"] = None
        state["preprocessing_report"] = None

    mapping = state.get("column_mapping") or {}
    if not all(col in mapping for col in REQUIRED_COLUMNS):
        return (
            jsonify(
                {
                    "error": "Required column mapping is incomplete. Please map Date, Open, High, Low, Close, and Volume.",
                    "column_detection": state.get("column_detection"),
                }
            ),
            400,
        )

    mapped_df = apply_column_mapping(raw_df, mapping)
    validation_report = validate_dataset(mapped_df)
    state["validation_report"] = validation_report
    if state.get("status") == "awaiting_mapping":
        state["status"] = "validated"

    save_state(current_app.config["STATE_FILE"], state)

    return jsonify(
        {
            "dataset_id": state["dataset_id"],
            "status": state["status"],
            "column_mapping": mapping,
            "validation": validation_report,
        }
    )


@dataset_bp.route("/dataset/preprocess", methods=["POST"])
def preprocess_active_dataset():
    """Preprocess the uploaded dataset and save cleaned output separately."""
    state, err = _load_active_state()
    if err:
        return err

    mapping = state.get("column_mapping") or {}
    if not all(col in mapping for col in REQUIRED_COLUMNS):
        return jsonify({"error": "Cannot preprocess before required columns are mapped."}), 400

    payload = request.get_json(silent=True) or {}
    missing_method = str(payload.get("missing_method", "ffill")).strip().lower()
    remove_duplicates = bool(payload.get("remove_duplicates", True))
    sort_ascending = bool(payload.get("sort_ascending", True))

    if missing_method not in VALID_MISSING_METHODS:
        return (
            jsonify(
                {
                    "error": f"Invalid missing_method '{missing_method}'. Supported methods: drop, ffill, median."
                }
            ),
            400,
        )

    raw_path = resolve_safe_path(current_app.config["UPLOAD_FOLDER"], state["stored_filename"])
    try:
        raw_df = read_csv_file(raw_path)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    mapped_df = apply_column_mapping(raw_df, mapping)

    try:
        cleaned_df, prep_report = preprocess_dataset(
            mapped_df,
            missing_method=missing_method,
            remove_duplicates=remove_duplicates,
            sort_ascending=sort_ascending,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if cleaned_df.empty:
        return jsonify({"error": "Preprocessing resulted in an empty dataset. Try a different missing-value strategy."}), 400

    processed_folder = current_app.config["PROCESSED_FOLDER"]
    processed_folder.mkdir(parents=True, exist_ok=True)
    processed_filename = f"cleaned_{state['dataset_id']}.csv"
    processed_path = resolve_safe_path(processed_folder, processed_filename)
    cleaned_df.to_csv(processed_path, index=False)

    processed_at = datetime.now(timezone.utc).isoformat()
    post_validation = validate_dataset(cleaned_df)
    summary = compute_dataset_summary(cleaned_df, post_validation)

    state["processed_filename"] = processed_filename
    state["processed_at"] = processed_at
    state["preprocessing_report"] = prep_report
    state["post_validation_report"] = post_validation
    state["status"] = "processed"
    save_state(current_app.config["STATE_FILE"], state)

    return jsonify(
        {
            "message": "Dataset preprocessed and saved separately.",
            "dataset_id": state["dataset_id"],
            "status": state["status"],
            "processed_at": processed_at,
            "preprocessing_report": prep_report,
            "validation_after_preprocessing": post_validation,
            "summary": summary,
        }
    )


@dataset_bp.route("/dataset/summary", methods=["GET"])
def get_dataset_summary():
    """Return dataset overview, price statistics, validation, and processing metadata."""
    state = load_state(current_app.config["STATE_FILE"])
    if not state or not state.get("stored_filename"):
        return jsonify(
            {
                "has_dataset": False,
                "company": current_app.config["COMPANY_NAME"],
                "symbol": current_app.config["COMPANY_SYMBOL"],
                "message": "No dataset uploaded yet.",
            }
        )

    try:
        df, source = _load_dataframe(state, prefer_processed=True)
    except (ValueError, FileNotFoundError):
        return jsonify(
            {
                "has_dataset": False,
                "company": current_app.config["COMPANY_NAME"],
                "symbol": current_app.config["COMPANY_SYMBOL"],
                "message": "Active dataset file is unavailable. Please upload a CSV.",
            }
        )

    summary = None
    if source != "raw_unmapped":
        active_val = state.get("post_validation_report") if source == "processed" else state.get("validation_report")
        summary = compute_dataset_summary(df, active_val)

    profile = state.get("company_profile")
    comp_name = (profile.get("company_name") if profile else None) or state.get("company_name") or state.get("company")
    comp_ticker = (profile.get("ticker") if profile else None) or state.get("ticker") or state.get("symbol")

    return jsonify(
        {
            "has_dataset": True,
            "dataset_id": state["dataset_id"],
            "company": comp_name,
            "company_name": comp_name,
            "ticker": comp_ticker,
            "symbol": comp_ticker,
            "has_company_profile": bool(profile),
            "company_profile": profile,
            "original_filename": state.get("original_filename"),
            "file_size_bytes": state.get("file_size_bytes"),
            "uploaded_at": state.get("uploaded_at"),
            "processed_at": state.get("processed_at"),
            "status": state.get("status"),
            "source": source,
            "column_detection": state.get("column_detection"),
            "column_mapping": state.get("column_mapping"),
            "validation_report": state.get("validation_report"),
            "preprocessing_report": state.get("preprocessing_report"),
            "post_validation_report": state.get("post_validation_report"),
            "summary": summary,
        }
    )


@dataset_bp.route("/dataset/preview", methods=["GET"])
def get_dataset_preview():
    """Return paginated rows from either processed or raw dataset."""
    state, err = _load_active_state()
    if err:
        return err

    requested_source = request.args.get("source", "auto").lower()
    prefer_processed = requested_source != "raw"

    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), 200)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify({"error": "Invalid pagination parameters."}), 400

    try:
        df, actual_source = _load_dataframe(state, prefer_processed=prefer_processed)
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"error": f"Unable to load dataset preview: {exc}"}), 400

    records = dataframe_to_records(df, limit=limit, offset=offset)
    return jsonify(
        {
            "has_dataset": True,
            "dataset_id": state["dataset_id"],
            "source": actual_source,
            **records,
        }
    )


@dataset_bp.route("/dataset/chart-data", methods=["GET"])
def get_chart_data():
    """Return Chart.js-ready OHLCV arrays from actual uploaded/processed dataset."""
    state, err = _load_active_state()
    if err:
        return err

    requested_source = request.args.get("source", "auto").lower()
    prefer_processed = requested_source != "raw"

    try:
        df, actual_source = _load_dataframe(state, prefer_processed=prefer_processed)
    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"error": f"Unable to load chart data: {exc}"}), 400

    if actual_source == "raw_unmapped":
        return jsonify({"error": "Required columns are not mapped yet. Complete column mapping first."}), 400

    chart = build_chart_data(df)
    return jsonify(
        {
            "has_dataset": True,
            "dataset_id": state["dataset_id"],
            "company": state.get("company", current_app.config["COMPANY_NAME"]),
            "ticker": state.get("ticker", state.get("symbol", current_app.config["COMPANY_SYMBOL"])),
            "source": actual_source,
            **chart,
        }
    )


@dataset_bp.route("/dataset/download", methods=["GET"])
def download_cleaned_dataset():
    """Download the cleaned/preprocessed CSV dataset without exposing internal server paths."""
    state, err = _load_active_state()
    if err:
        return err

    proc_name = state.get("processed_filename")
    if not proc_name:
        return jsonify({"error": "No preprocessed dataset available yet. Run preprocessing first."}), 404

    proc_path = resolve_safe_path(current_app.config["PROCESSED_FOLDER"], proc_name)
    if not proc_path.exists():
        return jsonify({"error": "Preprocessed dataset file not found."}), 404

    download_name = f"cleaned_{state.get('original_filename') or 'dataset.csv'}"
    return send_file(proc_path, mimetype="text/csv", as_attachment=True, download_name=download_name)
