"""Upload API routes for CSV ingestion and automatic column detection."""

from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request

from services.csv_service import apply_column_mapping, identify_columns, read_csv_file
from services.preprocessing_service import compute_dataset_summary
from services.validation_service import validate_dataset
from utils.file_utils import (
    allowed_file,
    generate_safe_filename,
    get_file_size_bytes,
    resolve_safe_path,
    sanitize_display_filename,
    save_state,
    validate_csv_content,
)

upload_bp = Blueprint("upload", __name__)


@upload_bp.route("/upload", methods=["POST"])
def upload_csv():
    """Handle Tata Steel CSV upload, content validation, and initial analysis."""
    if "file" not in request.files:
        return jsonify({"error": "No file part found in request. Please select a CSV file."}), 400

    file = request.files["file"]
    if not file or not file.filename or file.filename.strip() == "":
        return jsonify({"error": "No file selected for upload."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Only .csv files are supported."}), 400

    upload_folder = current_app.config["UPLOAD_FOLDER"]
    upload_folder.mkdir(parents=True, exist_ok=True)

    display_name = sanitize_display_filename(file.filename)
    dataset_id, safe_filename = generate_safe_filename(display_name, prefix="tatasteel")
    target_path = resolve_safe_path(upload_folder, safe_filename)

    try:
        file.save(target_path)
    except OSError:
        return jsonify({"error": "Failed to store uploaded file."}), 500

    is_valid_csv, content_error = validate_csv_content(target_path)
    if not is_valid_csv:
        target_path.unlink(missing_ok=True)
        return jsonify({"error": content_error}), 400

    try:
        df = read_csv_file(target_path)
    except ValueError as exc:
        target_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400

    file_size = get_file_size_bytes(target_path)
    column_detection = identify_columns(list(df.columns))
    uploaded_at = datetime.now(timezone.utc).isoformat()

    # Do not infer or hardcode company from filename or prices; await explicit Company Information form
    raw_company = (request.form.get("company") or "").strip()
    raw_ticker = (request.form.get("ticker") or request.form.get("symbol") or "").strip().upper()

    state = {
        "dataset_id": dataset_id,
        "company": raw_company or None,
        "company_name": raw_company or None,
        "ticker": raw_ticker or None,
        "symbol": raw_ticker or None,
        "company_profile": None,
        "original_filename": display_name,
        "stored_filename": safe_filename,
        "file_size_bytes": file_size,
        "uploaded_at": uploaded_at,
        "processed_filename": None,
        "processed_at": None,
        "column_detection": column_detection,
        "column_mapping": column_detection["mapping"],
        "validation_report": None,
        "preprocessing_report": None,
        "status": "awaiting_mapping" if column_detection["needs_user_mapping"] else "validated",
    }

    summary = None
    if not column_detection["needs_user_mapping"]:
        mapped_df = apply_column_mapping(df, column_detection["mapping"])
        validation_report = validate_dataset(mapped_df)
        state["validation_report"] = validation_report
        summary = compute_dataset_summary(mapped_df, validation_report)

    save_state(current_app.config["STATE_FILE"], state)

    return (
        jsonify(
            {
                "message": (
                    "CSV uploaded. Please confirm or complete column mapping."
                    if column_detection["needs_user_mapping"]
                    else "CSV uploaded and validated successfully."
                ),
                "dataset_id": dataset_id,
                "company": state["company"],
                "company_name": state["company_name"],
                "ticker": state["ticker"],
                "symbol": state["symbol"],
                "has_company_profile": False,
                "original_filename": display_name,
                "file_size_bytes": file_size,
                "uploaded_at": uploaded_at,
                "status": state["status"],
                "needs_column_mapping": column_detection["needs_user_mapping"],
                "column_detection": column_detection,
                "validation": state["validation_report"],
                "summary": summary,
            }
        ),
        201,
    )
