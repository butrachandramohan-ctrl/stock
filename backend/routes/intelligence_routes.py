"""Flask API routes for Gemini company research and market intelligence."""

from typing import Any, Optional

from flask import Blueprint, current_app, jsonify, request, send_file

from services.company_profile_service import load_company_profile
from services.company_research_service import load_cached_research
from services.csv_service import read_csv_file
from services.gemini_service import get_gemini_config, test_gemini_connection
from services.intelligence_analysis_service import load_latest_report
from services.market_intelligence_service import (
    get_intelligence_job_status,
    start_analysis_job,
    start_research_job,
)
from services.pdf_report_service import generate_research_report_files
from services.technical_analysis_service import compute_technical_analysis
from utils.file_utils import load_state, resolve_safe_path

intelligence_bp = Blueprint("intelligence", __name__)


def _resolve_company_context(payload: Optional[dict[str, Any]] = None) -> tuple[Optional[dict[str, Any]], Optional[str], Optional[tuple[Any, int]]]:
    """Resolve saved company profile and dataset_id from uploaded dataset or explicit payload."""
    state = load_state(current_app.config["STATE_FILE"])
    payload = payload or {}

    dataset_id = (payload.get("dataset_id") or (state.get("dataset_id") if state else "") or "").strip()
    profile = load_company_profile(current_app.config["PROFILES_FOLDER"], dataset_id) if dataset_id else None

    if not profile and isinstance(payload.get("company_profile"), dict):
        profile = payload["company_profile"]
    elif not profile and payload.get("company_name") and payload.get("ticker"):
        profile = {
            "company_name": str(payload["company_name"]).strip(),
            "ticker": str(payload["ticker"]).strip().upper(),
            "industry": str(payload.get("industry") or "General").strip(),
            "company_description": str(payload.get("company_description") or "").strip(),
            "exchange": str(payload.get("exchange") or "").strip().upper(),
            "website": str(payload.get("website") or "").strip(),
        }

    if not profile or not profile.get("company_name"):
        return None, None, (
            jsonify({"error": "Company profile is required before running Gemini research. Please complete the Company Information form."}),
            400,
        )

    return profile, dataset_id or "standalone", None


@intelligence_bp.route("/intelligence/status", methods=["GET"])
def intelligence_status():
    """Return Gemini configuration status (never exposing API key), cache state, and job status."""
    if request.args.get("test", "false").lower() == "true":
        test_gemini_connection()

    cfg = get_gemini_config()
    ttl = current_app.config["INTELLIGENCE_CACHE_TTL_MINUTES"]
    intel_folder = current_app.config["INTELLIGENCE_FOLDER"]

    state = load_state(current_app.config["STATE_FILE"])
    company_name = (state.get("company_name") or state.get("company")) if state else None
    ticker = (state.get("ticker") or state.get("symbol")) if state else None
    dataset_id = state.get("dataset_id") if state else None

    cached_research = (
        load_cached_research(intel_folder, company_name, ticker, dataset_id, ttl_minutes=ttl)
        if company_name and ticker and dataset_id
        else None
    )
    latest_report = (
        load_latest_report(intel_folder, company_name, ticker, dataset_id)
        if company_name and ticker and dataset_id
        else None
    )
    job = get_intelligence_job_status()

    return jsonify(
        {
            "gemini": cfg,
            "job": job,
            "active_company": company_name,
            "active_ticker": ticker,
            "active_dataset_id": dataset_id,
            "has_research": cached_research is not None,
            "research_retrieved_at": cached_research.get("retrieved_at") if cached_research else None,
            "research_cache_expired": cached_research.get("cache_expired") if cached_research else None,
            "has_report": latest_report is not None,
            "report_generated_at": latest_report.get("generated_at") if latest_report else None,
        }
    )


@intelligence_bp.route("/intelligence/research", methods=["POST"])
def trigger_company_research():
    """Start company & industry intelligence research via Gemini for the active company."""
    cfg = get_gemini_config()
    if not cfg["configured"]:
        return jsonify({"error": "Gemini API key is not configured in backend .env."}), 503

    payload = request.get_json(silent=True) or {}
    profile, dataset_id, err = _resolve_company_context(payload)
    if err:
        return err

    force_refresh = bool(payload.get("force_refresh", False))

    try:
        job = start_research_job(
            intelligence_folder=current_app.config["INTELLIGENCE_FOLDER"],
            company_profile=profile,
            dataset_id=dataset_id,
            ttl_minutes=current_app.config["INTELLIGENCE_CACHE_TTL_MINUTES"],
            force_refresh=force_refresh,
        )
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409

    return jsonify({"message": f"Company intelligence research started for {profile['company_name']} ({profile['ticker']}).", "job": job}), 202


@intelligence_bp.route("/intelligence/research/latest", methods=["GET"])
def get_latest_research():
    """Return the latest cached company research matching the active company and dataset."""
    profile, dataset_id, err = _resolve_company_context(
        {
            "company_name": request.args.get("company"),
            "ticker": request.args.get("ticker"),
            "dataset_id": request.args.get("dataset_id"),
        }
    )
    if err:
        return err

    cached = load_cached_research(
        current_app.config["INTELLIGENCE_FOLDER"],
        company_name=profile["company_name"],
        ticker=profile["ticker"],
        dataset_id=dataset_id,
        ttl_minutes=current_app.config["INTELLIGENCE_CACHE_TTL_MINUTES"],
    )
    if not cached:
        return jsonify({"error": f"No company research has been generated yet for {profile['company_name']} ({profile['ticker']})."}), 404
    return jsonify(cached)


@intelligence_bp.route("/intelligence/analyze", methods=["POST"])
def trigger_intelligence_analysis():
    """Synthesize verified company research with actual Step 2 LSTM outputs."""
    cfg = get_gemini_config()
    if not cfg["configured"]:
        return jsonify({"error": "Gemini API key is not configured in backend .env."}), 503

    payload = request.get_json(silent=True) or {}
    profile, dataset_id, err = _resolve_company_context(payload)
    if err:
        return err

    force_refresh = bool(payload.get("force_refresh", False))

    try:
        job = start_analysis_job(
            state_file=current_app.config["STATE_FILE"],
            processed_folder=current_app.config["PROCESSED_FOLDER"],
            models_folder=current_app.config["MODELS_FOLDER"],
            intelligence_folder=current_app.config["INTELLIGENCE_FOLDER"],
            company_profile=profile,
            dataset_id=dataset_id,
            ttl_minutes=current_app.config["INTELLIGENCE_CACHE_TTL_MINUTES"],
            force_refresh_research=force_refresh,
        )
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409

    return jsonify({"message": f"Market intelligence analysis started for {profile['company_name']} ({profile['ticker']}).", "job": job}), 202


@intelligence_bp.route("/intelligence/report", methods=["GET"])
def get_intelligence_report():
    """Return the latest validated Market Intelligence Report for the active company."""
    profile, dataset_id, err = _resolve_company_context(
        {
            "company_name": request.args.get("company"),
            "ticker": request.args.get("ticker"),
            "dataset_id": request.args.get("dataset_id"),
        }
    )
    if err:
        return err

    report = load_latest_report(
        current_app.config["INTELLIGENCE_FOLDER"],
        company_name=profile["company_name"],
        ticker=profile["ticker"],
        dataset_id=dataset_id,
    )
    if not report:
        return jsonify({"error": f"No market intelligence report has been generated yet for {profile['company_name']} ({profile['ticker']})."}), 404
    if report.get("company_name") != profile["company_name"] or report.get("ticker") != profile["ticker"]:
        return jsonify({"error": "Company context mismatch on cached report. Please run fresh research."}), 409
    return jsonify(report)


@intelligence_bp.route("/intelligence/technical", methods=["GET"])
def get_technical_analysis():
    """Return deterministic technical analysis calculated from the uploaded dataset."""
    state = load_state(current_app.config["STATE_FILE"])
    if not state or not state.get("stored_filename"):
        return jsonify({"error": "No dataset uploaded yet."}), 404

    filename = state.get("processed_filename") or state.get("stored_filename")
    folder = current_app.config["PROCESSED_FOLDER"] if state.get("processed_filename") else current_app.config["UPLOAD_FOLDER"]
    path = resolve_safe_path(folder, filename)
    try:
        df = read_csv_file(path)
        tech = compute_technical_analysis(df)
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(tech)


@intelligence_bp.route("/intelligence/report/<fmt>", methods=["GET"])
def download_intelligence_report_file(fmt: str):
    """Generate and download the standalone Company Stock Research Report as PDF or JSON."""
    fmt_lower = fmt.lower()
    if fmt_lower not in {"pdf", "json"}:
        return jsonify({"error": "Unsupported format. Use 'pdf' or 'json'."}), 400

    profile, dataset_id, err = _resolve_company_context(
        {
            "company_name": request.args.get("company"),
            "ticker": request.args.get("ticker"),
            "dataset_id": request.args.get("dataset_id"),
        }
    )
    if err:
        return err

    report = load_latest_report(
        current_app.config["INTELLIGENCE_FOLDER"],
        company_name=profile["company_name"],
        ticker=profile["ticker"],
        dataset_id=dataset_id,
    )
    if not report:
        return jsonify({"error": "No intelligence report available yet. Generate the report first."}), 404

    out_dir = current_app.config["INTELLIGENCE_FOLDER"] / f"export_{dataset_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path, json_path = generate_research_report_files(out_dir, {**report, "analysis_id": report.get("analysis_id") or dataset_id})
    target = pdf_path if fmt_lower == "pdf" else json_path
    return send_file(target, as_attachment=True, download_name=target.name)
