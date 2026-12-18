"""Flask API routes for managing company profiles associated with uploaded datasets."""

from flask import Blueprint, current_app, jsonify, request

from services.company_profile_service import load_company_profile, save_company_profile
from utils.file_utils import load_state

company_bp = Blueprint("company", __name__)

KNOWN_COMPANY_SUGGESTIONS = [
    {"company": "Tata Steel Limited", "ticker": "TATASTEEL", "exchange": "NSE"},
    {"company": "Reliance Industries Limited", "ticker": "RELIANCE", "exchange": "NSE"},
    {"company": "Lalithaa Jewellery Mart Limited", "ticker": "LALITHAA", "exchange": "NSE", "bse_code": "544879"},
    {"company": "Jio Financial Services Limited", "ticker": "JIOFIN", "exchange": "NSE"},
    {"company": "Infosys Limited", "ticker": "INFY", "exchange": "NSE"},
    {"company": "Tata Consultancy Services Limited", "ticker": "TCS", "exchange": "NSE"},
    {"company": "HDFC Bank Limited", "ticker": "HDFCBANK", "exchange": "NSE"},
    {"company": "ICICI Bank Limited", "ticker": "ICICIBANK", "exchange": "NSE"},
    {"company": "State Bank of India", "ticker": "SBIN", "exchange": "NSE"},
    {"company": "Wipro Limited", "ticker": "WIPRO", "exchange": "NSE"},
    {"company": "Bharti Airtel Limited", "ticker": "BHARTIARTL", "exchange": "NSE"},
    {"company": "ITC Limited", "ticker": "ITC", "exchange": "NSE"},
    {"company": "Larsen & Toubro Limited", "ticker": "LT", "exchange": "NSE"},
    {"company": "Apple Inc.", "ticker": "AAPL", "exchange": "NASDAQ"},
    {"company": "Microsoft Corporation", "ticker": "MSFT", "exchange": "NASDAQ"},
    {"company": "Alphabet Inc.", "ticker": "GOOGL", "exchange": "NASDAQ"},
    {"company": "Amazon.com Inc.", "ticker": "AMZN", "exchange": "NASDAQ"},
    {"company": "NVIDIA Corporation", "ticker": "NVDA", "exchange": "NASDAQ"},
]


@company_bp.route("/company/suggestions", methods=["GET"])
def get_company_suggestions():
    """Return optional ticker and exchange suggestions matching a company query."""
    query = (request.args.get("q") or "").strip().lower()
    if len(query) < 2:
        return jsonify({"suggestions": []})

    matches = [
        item for item in KNOWN_COMPANY_SUGGESTIONS
        if query in item["company"].lower() or query in item["ticker"].lower()
    ][:5]
    return jsonify({"suggestions": matches})


@company_bp.route("/company/profile", methods=["POST"])
def create_or_save_company_profile():
    """Save company profile details for an uploaded dataset_id."""
    payload = request.get_json(silent=True) or {}
    state = load_state(current_app.config["STATE_FILE"])
    dataset_id = str(payload.get("dataset_id") or (state.get("dataset_id") if state else "") or "").strip()

    if not dataset_id:
        return jsonify({"error": "No uploaded dataset found. Please upload a CSV dataset first."}), 400

    try:
        profile = save_company_profile(
            profiles_folder=current_app.config["PROFILES_FOLDER"],
            state_file=current_app.config["STATE_FILE"],
            dataset_id=dataset_id,
            payload=payload,
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"message": "Company profile saved successfully.", "profile": profile}), 200


@company_bp.route("/company/profile/<dataset_id>", methods=["GET"])
def get_company_profile(dataset_id: str):
    """Retrieve the saved company profile for dataset_id."""
    profile = load_company_profile(current_app.config["PROFILES_FOLDER"], dataset_id)
    if not profile:
        return jsonify({"error": f"No company profile found for dataset '{dataset_id}'."}), 404
    return jsonify({"profile": profile}), 200


@company_bp.route("/company/profile/<dataset_id>", methods=["PUT"])
def update_company_profile(dataset_id: str):
    """Update the saved company profile for dataset_id."""
    payload = request.get_json(silent=True) or {}
    try:
        profile = save_company_profile(
            profiles_folder=current_app.config["PROFILES_FOLDER"],
            state_file=current_app.config["STATE_FILE"],
            dataset_id=dataset_id,
            payload=payload,
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"message": "Company profile updated successfully.", "profile": profile}), 200
