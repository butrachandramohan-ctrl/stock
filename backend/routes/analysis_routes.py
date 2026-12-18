"""Flask API routes for automated complete analysis and downloadable PDF/JSON reports."""

import io
import json
import time
from datetime import datetime, timezone

from pathlib import Path
from flask import Blueprint, current_app, jsonify, request, send_file

from services.analysis_db import (
    delete_analysis_record,
    get_analysis_record,
    list_analysis_records,
    upsert_analysis_record,
)
from services.automated_analysis_service import (
    _get_lock,
    is_analysis_active,
    retry_automated_analysis,
    start_automated_analysis,
)
from services.cloudinary_service import (
    CloudinaryServiceError,
    fetch_cloudinary_bytes,
)
from services.report_storage import (
    REPORT_FILENAMES,
    delete_analysis_by_id,
    find_analysis_dir_by_id,
    list_all_analyses,
    resolve_report_file,
    save_analysis_state,
)

analysis_bp = Blueprint("analysis", __name__)


def _get_db_path() -> Path:
    return Path(
        current_app.config.get("ANALYSIS_DB_PATH")
        or (Path(current_app.config["PROCESSED_FOLDER"]) / "analysis_history.db")
    )


def _load_run_by_id(analysis_id: str):
    try:
        from services.report_storage import validate_analysis_id
        validate_analysis_id(analysis_id)
    except ValueError as exc:
        return None, (jsonify({"error": str(exc)}), 400)

    db_path = _get_db_path()
    record = get_analysis_record(db_path, analysis_id)
    if record is not None:
        return record, None

    try:
        analysis_dir = find_analysis_dir_by_id(current_app.config["REPORTS_FOLDER"], analysis_id)
    except ValueError as exc:
        return None, (jsonify({"error": str(exc)}), 400)
    if not analysis_dir:
        return None, (jsonify({"error": f"Analysis '{analysis_id}' not found."}), 404)

    state_path = analysis_dir / "analysis_state.json"
    if not state_path.exists():
        return None, (jsonify({"error": f"Analysis '{analysis_id}' not found."}), 404)

    for attempt in range(6):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            upsert_analysis_record(db_path, state)
            return state, None
        except (PermissionError, json.JSONDecodeError):
            if attempt == 5:
                return None, (jsonify({"error": "Analysis state is temporarily locked; please retry."}), 503)
            time.sleep(0.025)


@analysis_bp.route("/analysis/start", methods=["POST"])
def start_complete_analysis():
    """Start Pipeline A (LSTM) and Pipeline B (Gemini Research) concurrently."""
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    company = payload.get("company_name") or payload.get("company")
    if company is not None:
        company = str(company).strip()
        if not company:
            return jsonify({"error": "company must be a non-empty string."}), 400
    ticker = payload.get("ticker") or payload.get("symbol")
    if ticker is not None:
        ticker = str(ticker).strip().upper()

    try:
        horizon = int(payload.get("forecast_horizon", current_app.config["DEFAULT_MODEL_CONFIG"]["forecast_horizon"]))
    except (TypeError, ValueError):
        return jsonify({"error": "forecast_horizon must be an integer between 1 and 60."}), 400

    if not (1 <= horizon <= 60):
        return jsonify({"error": "forecast_horizon must be between 1 and 60 trading days."}), 400

    force_retrain = bool(payload.get("force_retrain_lstm", payload.get("force_retrain", False)))
    force_refresh_research = bool(payload.get("force_refresh_research", False))

    try:
        state = start_automated_analysis(
            app_config=dict(current_app.config),
            company=company,
            ticker=ticker,
            forecast_horizon=horizon,
            model_config_overrides=payload.get("model_config"),
            force_retrain=force_retrain,
            force_refresh_research=force_refresh_research,
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"message": "Automated analysis started.", "analysis_id": state["analysis_id"], "state": state}), 202


@analysis_bp.route("/analysis/retry/<analysis_id>", methods=["POST"])
def retry_analysis(analysis_id: str):
    """Retry failed pipeline(s) for an existing analysis run without losing successful outputs."""
    payload = request.get_json(silent=True) or {}
    target_pipeline = str(payload.get("pipeline", "failed")).lower()
    if target_pipeline not in {"failed", "all", "lstm", "research"}:
        return jsonify({"error": "pipeline must be one of: failed, all, lstm, research."}), 400

    try:
        state = retry_automated_analysis(dict(current_app.config), analysis_id, target_pipeline=target_pipeline)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409

    return jsonify({"message": "Retry started.", "analysis_id": analysis_id, "state": state}), 202


@analysis_bp.route("/analysis/status/<analysis_id>", methods=["GET"])
def get_analysis_status(analysis_id: str):
    """Return live pipeline and step-level progress for an analysis run."""
    try:
        state, err = _load_run_by_id(analysis_id)
        if err:
            return err

        # Recover runs left in 'running'/'queued' if the worker restarted mid-execution
        if state.get("overall_status") in {"running", "queued"} and not is_analysis_active(analysis_id):
            last_ts = state.get("updated_at") or state.get("created_at")
            stale = False
            if last_ts:
                try:
                    age_sec = (datetime.now(timezone.utc) - datetime.fromisoformat(last_ts)).total_seconds()
                    stale = age_sec > 120
                except ValueError:
                    stale = False
            if stale:
                now_iso = datetime.now(timezone.utc).isoformat()
                for p in (state.get("pipelines") or {}).values():
                    if isinstance(p, dict) and p.get("status") in {"running", "pending"}:
                        p["status"] = "failed"
                        p["error"] = p.get("error") or "Interrupted due to server restart. Use Retry to resume."
                        p["completed_at"] = now_iso
                state["overall_status"] = "failed"
                state["current_stage"] = "failed"
                state["completed_at"] = now_iso
                state["updated_at"] = now_iso
                state["error"] = "Analysis interrupted due to server restart. Use Retry to resume."
                analysis_dir = find_analysis_dir_by_id(current_app.config["REPORTS_FOLDER"], analysis_id)
                with _get_lock(analysis_id):
                    if analysis_dir:
                        save_analysis_state(analysis_dir, state)
                    upsert_analysis_record(_get_db_path(), state)

        return jsonify(
            {
                "analysis_id": state["analysis_id"],
                "company": state.get("company"),
                "company_id": state.get("company_id"),
                "dataset_id": state.get("dataset_id"),
                "overall_status": state.get("overall_status"),
                "current_stage": state.get("current_stage"),
                "progress_percent": state.get("progress_percent", 0),
                "error": state.get("error"),
                "created_at": state.get("created_at"),
                "updated_at": state.get("updated_at"),
                "completed_at": state.get("completed_at"),
                "forecast_horizon": state.get("forecast_horizon"),
                "pipelines": state.get("pipelines", {}),
                "reports": state.get("reports", {}),
            }
        )
    except Exception as exc:
        current_app.logger.exception("Error retrieving status for analysis '%s': %s", analysis_id, exc)
        return jsonify({"error": "Failed to retrieve analysis status."}), 500


@analysis_bp.route("/analysis/results/<analysis_id>", methods=["GET"])
def get_analysis_results(analysis_id: str):
    """Return full analysis outputs and report availability for an analysis run."""
    state, err = _load_run_by_id(analysis_id)
    if err:
        return err
    return jsonify(state)


@analysis_bp.route("/analysis/list", methods=["GET"])
def list_analyses():
    """List all previous analysis runs from DB and disk so reports remain downloadable."""
    db_runs = list_analysis_records(_get_db_path())
    disk_runs = list_all_analyses(current_app.config["REPORTS_FOLDER"])
    merged: dict[str, dict] = {}
    for run in disk_runs:
        if run.get("analysis_id"):
            merged[run["analysis_id"]] = run
    for run in db_runs:
        if run.get("analysis_id"):
            merged[run["analysis_id"]] = run
    runs = sorted(merged.values(), key=lambda r: r.get("created_at") or "", reverse=True)
    return jsonify({"analyses": runs})


@analysis_bp.route("/reports/<analysis_id>", methods=["GET"])
def get_report_manifest(analysis_id: str):
    """Return available report download links for an analysis run."""
    state, err = _load_run_by_id(analysis_id)
    if err:
        return err

    reports = state.get("reports", {})
    base = f"/api/reports/{analysis_id}"
    return jsonify(
        {
            "analysis_id": analysis_id,
            "company": state.get("company"),
            "overall_status": state.get("overall_status"),
            "reports": {
                "lstm": {
                    **reports.get("lstm", {}),
                    "pdf_url": f"{base}/lstm/pdf" if reports.get("lstm", {}).get("pdf") else None,
                    "json_url": f"{base}/lstm/json" if reports.get("lstm", {}).get("json") else None,
                },
                "research": {
                    **reports.get("research", {}),
                    "pdf_url": f"{base}/research/pdf" if reports.get("research", {}).get("pdf") else None,
                    "json_url": f"{base}/research/json" if reports.get("research", {}).get("json") else None,
                },
                "combined": {
                    **reports.get("combined", {}),
                    "pdf_url": f"{base}/combined/pdf" if reports.get("combined", {}).get("pdf") else None,
                    "json_url": f"{base}/combined/json" if reports.get("combined", {}).get("json") else None,
                },
            },
        }
    )


@analysis_bp.route("/reports/<analysis_id>/<report_type>/<fmt>", methods=["GET"])
def download_report(analysis_id: str, report_type: str, fmt: str):
    """Securely serve a generated PDF or JSON report from local storage or Cloudinary."""
    key = (report_type.lower(), fmt.lower())
    if key not in REPORT_FILENAMES:
        return jsonify({"error": "Unsupported report type or format."}), 400

    mimetype = "application/pdf" if fmt.lower() == "pdf" else "application/json"
    download_name = REPORT_FILENAMES[key]

    try:
        file_path = resolve_report_file(current_app.config["REPORTS_FOLDER"], analysis_id, report_type, fmt)
        return send_file(
            file_path,
            mimetype=mimetype,
            as_attachment=True,
            download_name=file_path.name,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        # Fallback to Cloudinary if metadata has a stored secure_url.
        state, err = _load_run_by_id(analysis_id)
        if not err and state:
            cloud_meta = (
                state.get("reports", {})
                .get(report_type.lower(), {})
                .get("cloudinary", {})
                .get(fmt.lower(), {})
            )
            secure_url = cloud_meta.get("secure_url") if isinstance(cloud_meta, dict) else None
            if secure_url:
                try:
                    data = fetch_cloudinary_bytes(secure_url)
                    return send_file(
                        io.BytesIO(data),
                        mimetype=mimetype,
                        as_attachment=True,
                        download_name=download_name,
                    )
                except CloudinaryServiceError as cloud_exc:
                    current_app.logger.exception("Cloudinary download failed for %s/%s: %s", analysis_id, report_type, cloud_exc)
                    return jsonify({"error": str(cloud_exc)}), 502
        return jsonify({"error": str(exc)}), 404


@analysis_bp.route("/analysis/<analysis_id>", methods=["DELETE"])
def delete_analysis_run(analysis_id: str):
    """Delete a stored analysis run, its DB record, Cloudinary assets, and generated report files."""
    try:
        with _get_lock(analysis_id):
            db_path = _get_db_path()
            analysis_dir = find_analysis_dir_by_id(current_app.config["REPORTS_FOLDER"], analysis_id)
            if analysis_dir and analysis_dir.exists():
                delete_analysis_by_id(
                    current_app.config["REPORTS_FOLDER"],
                    analysis_id,
                    app_config=current_app.config,
                )
                delete_analysis_record(db_path, analysis_id)
            else:
                deleted_from_db = delete_analysis_record(db_path, analysis_id)
                if not deleted_from_db:
                    return jsonify({"error": f"Analysis '{analysis_id}' not found."}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except CloudinaryServiceError as exc:
        current_app.logger.exception("Cloudinary delete failed for analysis '%s': %s", analysis_id, exc)
        return jsonify({"error": f"Cloud storage cleanup failed: {exc}"}), 502
    except Exception as exc:
        current_app.logger.exception("Failed to delete analysis '%s': %s", analysis_id, exc)
        return jsonify({"error": "Failed to delete analysis run due to a server error."}), 500

    return jsonify({"message": f"Analysis '{analysis_id}' deleted.", "analysis_id": analysis_id}), 200
