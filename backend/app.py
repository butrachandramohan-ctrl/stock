"""Flask application entry point for Tata Steel Market Intelligence Platform (Step 1)."""

import logging
import os
import sys
from pathlib import Path

# Ensure backend directory is on sys.path when run from project root or backend/
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config
from services.analysis_db import init_analysis_db
from routes.analysis_routes import analysis_bp
from routes.company_routes import company_bp
from routes.dataset_routes import dataset_bp
from routes.intelligence_routes import intelligence_bp
from routes.prediction_routes import prediction_bp
from routes.upload_routes import upload_bp
from utils.file_utils import load_state


def create_app(config_class: type[Config] = Config) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        static_folder=str(config_class.FRONTEND_FOLDER),
        static_url_path="",
    )
    app.config.from_object(config_class)

    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Ensure storage directories exist
    app.config["UPLOAD_FOLDER"].mkdir(parents=True, exist_ok=True)
    app.config["PROCESSED_FOLDER"].mkdir(parents=True, exist_ok=True)
    app.config["MODELS_FOLDER"].mkdir(parents=True, exist_ok=True)
    app.config["INTELLIGENCE_FOLDER"].mkdir(parents=True, exist_ok=True)
    app.config["PROFILES_FOLDER"].mkdir(parents=True, exist_ok=True)
    app.config["REPORTS_FOLDER"].mkdir(parents=True, exist_ok=True)
    if (
        app.config.get("ANALYSIS_DB_PATH") == Config.ANALYSIS_DB_PATH
        and app.config.get("PROCESSED_FOLDER") != Config.PROCESSED_FOLDER
    ):
        app.config["ANALYSIS_DB_PATH"] = app.config["PROCESSED_FOLDER"] / "analysis_history.db"
    db_path = Path(app.config.get("ANALYSIS_DB_PATH") or (app.config["PROCESSED_FOLDER"] / "analysis_history.db"))
    init_analysis_db(db_path)

    # Log clear startup warnings for missing optional/external credentials (never log secrets)
    logger = logging.getLogger(__name__)
    if not app.config.get("GEMINI_API_KEY"):
        logger.warning("GEMINI_API_KEY is not set; Gemini market research features will be unavailable.")
    if not app.config.get("CLOUDINARY_ENABLED"):
        logger.warning(
            "Cloudinary credentials (CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET) "
            "are incomplete; cloud report storage is disabled."
        )

    # Register API blueprints
    app.register_blueprint(upload_bp, url_prefix="/api")
    app.register_blueprint(company_bp, url_prefix="/api")
    app.register_blueprint(dataset_bp, url_prefix="/api")
    app.register_blueprint(prediction_bp, url_prefix="/api")
    app.register_blueprint(intelligence_bp, url_prefix="/api")
    app.register_blueprint(analysis_bp, url_prefix="/api")

    @app.route("/api/health", methods=["GET"])
    def health_check():
        state = load_state(app.config["STATE_FILE"])
        return jsonify(
            {
                "status": "ok",
                "service": "Tata Steel Market Intelligence API",
                "step": 1,
                "company": app.config["COMPANY_NAME"],
                "symbol": app.config["COMPANY_SYMBOL"],
                "has_dataset": bool(state and state.get("stored_filename")),
            }
        )

    @app.route("/api/<path:_subpath>", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def handle_unknown_api(_subpath: str):
        return jsonify({"error": "API endpoint not found."}), 404

    # Serve frontend pages cleanly
    @app.route("/", methods=["GET"])
    def serve_index():
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/<path:filename>", methods=["GET"])
    def serve_frontend(filename: str):
        if filename.startswith("api/"):
            return jsonify({"error": "API endpoint not found."}), 404
        target = Path(app.static_folder) / filename
        if target.exists() and target.is_file():
            return send_from_directory(app.static_folder, filename)
        return jsonify({"error": "Resource not found."}), 404

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        max_mb = app.config.get("MAX_UPLOAD_MB", 50)
        return jsonify({"error": f"File exceeds the maximum upload limit of {max_mb} MB."}), 413

    @app.errorhandler(404)
    def handle_not_found(_err):
        return jsonify({"error": "Endpoint or resource not found."}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_err):
        return jsonify({"error": "Method not allowed for this endpoint."}), 405

    @app.errorhandler(500)
    def handle_internal_error(_err):
        return jsonify({"error": "An internal server error occurred."}), 500

    @app.errorhandler(Exception)
    def handle_unhandled_exception(err):
        app.logger.exception("Unhandled server exception: %s", err)
        return jsonify({"error": "An internal server error occurred."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=Config.DEBUG,
    )
