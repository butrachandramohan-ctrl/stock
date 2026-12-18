"""Flask API routes for automated complete analysis and downloadable PDF/JSON reports."""

import json
import time

from flask import Blueprint, current_app, jsonify, request, send_file

from services.automated_analysis_service import (
    _get_lock,
    retry_automated_analysis,
    start_automated_analysis,
)
from services.report_storage import (
    delete_analysis_by_id,
    find_analysis_dir_by_id,
    list_all_analyses,
    resolve_report_file,
)

analysis_bp = Blueprint("analysis", __name__)


def _load_run_by_id(analysis_id: str):
    try:
        analysis_dir = find_analysis_dir_by_id(current_app.config["REPORTS_FOLDER"], analysis_id)
    except ValueError as exc:
        return None, (jsonify({"error": str(exc)}), 400)
    if not analysis_dir:
        return None, (jsonify({"error": f"Analysis '{analysis_id}' not found."}), 404)

    state_path = analysis_dir / "analysis_state.json"
    if not state_path.exists():
        return None, (jsonify({"error": "Analysis state file missing."}), 404)

    for attempt in range(6):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                return json.load(f), None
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
            app_config=current_app.config,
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
        state = retry_automated_analysis(current_app.config, analysis_id, target_pipeline=target_pipeline)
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
    state, err = _load_run_by_id(analysis_id)
    if err:
        return err

    return jsonify(
        {
            "analysis_id": state["analysis_id"],
            "company": state["company"],
            "overall_status": state["overall_status"],
            "created_at": state["created_at"],
            "forecast_horizon": state["forecast_horizon"],
            "pipelines": state["pipelines"],
            "reports": state["reports"],
        }
    )


@analysis_bp.route("/analysis/results/<analysis_id>", methods=["GET"])
def get_analysis_results(analysis_id: str):
    """Return full analysis outputs and report availability for an analysis run."""
    state, err = _load_run_by_id(analysis_id)
    if err:
        return err
    return jsonify(state)


@analysis_bp.route("/analysis/list", methods=["GET"])
def list_analyses():
    """List all previous analysis runs so reports remain downloadable without re-uploading."""
    runs = list_all_analyses(current_app.config["REPORTS_FOLDER"])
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
    """Securely serve a generated PDF or JSON report for a specific analysis_id."""
    try:
        file_path = resolve_report_file(current_app.config["REPORTS_FOLDER"], analysis_id, report_type, fmt)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404

    mimetype = "application/pdf" if fmt.lower() == "pdf" else "application/json"
    return send_file(
        file_path,
        mimetype=mimetype,
        as_attachment=True,
        download_name=file_path.name,
    )


@analysis_bp.route("/analysis/<analysis_id>", methods=["DELETE"])
def delete_analysis_run(analysis_id: str):
    """Delete a stored analysis run and its generated report files."""
    try:
        with _get_lock(analysis_id):
            delete_analysis_by_id(current_app.config["REPORTS_FOLDER"], analysis_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        current_app.logger.exception("Failed to delete analysis '%s': %s", analysis_id, exc)
        return jsonify({"error": "Failed to delete analysis run due to a server error."}), 500

    return jsonify({"message": f"Analysis '{analysis_id}' deleted.", "analysis_id": analysis_id}), 200
