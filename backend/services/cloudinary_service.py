"""Reusable Cloudinary storage service for uploading, retrieving, and deleting analysis reports and charts."""

import io
import logging
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import cloudinary
import cloudinary.uploader

logger = logging.getLogger(__name__)

CLOUDINARY_FOLDERS = {
    ("lstm", "pdf"): "stock-intelligence/lstm-reports",
    ("research", "pdf"): "stock-intelligence/research-reports",
    ("combined", "pdf"): "stock-intelligence/combined-reports",
    ("lstm", "json"): "stock-intelligence/json-reports",
    ("research", "json"): "stock-intelligence/json-reports",
    ("combined", "json"): "stock-intelligence/json-reports",
    ("chart", "png"): "stock-intelligence/charts",
}


class CloudinaryServiceError(RuntimeError):
    """Raised when a Cloudinary upload, fetch, or delete operation fails."""


def _get_credentials(app_config: Optional[Mapping[str, Any]] = None) -> tuple[str, str, str]:
    cfg = app_config or {}
    cloud_name = str(cfg.get("CLOUDINARY_CLOUD_NAME") or os.getenv("CLOUDINARY_CLOUD_NAME", "")).strip()
    api_key = str(cfg.get("CLOUDINARY_API_KEY") or os.getenv("CLOUDINARY_API_KEY", "")).strip()
    api_secret = str(cfg.get("CLOUDINARY_API_SECRET") or os.getenv("CLOUDINARY_API_SECRET", "")).strip()
    return cloud_name, api_key, api_secret


def is_cloudinary_configured(app_config: Optional[Mapping[str, Any]] = None) -> bool:
    """Return True when all required Cloudinary credentials are present."""
    cloud_name, api_key, api_secret = _get_credentials(app_config)
    return bool(cloud_name and api_key and api_secret)


def configure_cloudinary(app_config: Optional[Mapping[str, Any]] = None) -> None:
    """Configure the Cloudinary SDK from backend configuration/environment variables."""
    cloud_name, api_key, api_secret = _get_credentials(app_config)
    if not (cloud_name and api_key and api_secret):
        raise CloudinaryServiceError(
            "Cloudinary credentials are not configured. Set CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET in backend environment."
        )
    cloudinary.config(
        cloud_name=cloud_name,
        api_key=api_key,
        api_secret=api_secret,
        secure=True,
    )


def get_folder_for_asset(report_type: str, fmt: str) -> str:
    """Return the target Cloudinary folder for a given report type and format."""
    key = (report_type.lower(), fmt.lower())
    if key not in CLOUDINARY_FOLDERS:
        raise ValueError(f"Unsupported Cloudinary asset type: {report_type}/{fmt}")
    return CLOUDINARY_FOLDERS[key]


def _upload_with_retries(
    source: Any,
    folder: str,
    public_id: str,
    fmt: str,
    resource_type: str,
    max_retries: int = 3,
) -> dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            if isinstance(source, (bytes, bytearray)):
                upload_target: Any = io.BytesIO(source)
            else:
                upload_target = str(source)

            result = cloudinary.uploader.upload(
                upload_target,
                folder=folder,
                public_id=public_id,
                resource_type=resource_type,
                overwrite=True,
                use_filename=False,
                unique_filename=False,
            )
            return {
                "public_id": result["public_id"],
                "secure_url": result["secure_url"],
                "resource_type": result.get("resource_type", resource_type),
                "format": result.get("format") or fmt.lower(),
                "bytes": result.get("bytes"),
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Cloudinary upload attempt %d/%d failed for %s/%s: %s",
                attempt + 1,
                max_retries,
                folder,
                public_id,
                exc,
            )
            if attempt < max_retries - 1:
                time.sleep(0.2 * (attempt + 1))

    raise CloudinaryServiceError(f"Cloudinary upload failed for '{folder}/{public_id}': {last_exc}") from last_exc


def upload_report_file(
    file_path: Path,
    analysis_id: str,
    report_type: str,
    fmt: str,
    app_config: Optional[Mapping[str, Any]] = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Upload a generated PDF or JSON report file to its designated Cloudinary folder."""
    if not file_path.exists():
        raise FileNotFoundError(f"Report file not found for upload: {file_path}")

    configure_cloudinary(app_config)
    folder = get_folder_for_asset(report_type, fmt)
    public_id = f"{analysis_id}_{report_type}_{fmt.lower()}"
    return _upload_with_retries(
        source=file_path,
        folder=folder,
        public_id=public_id,
        fmt=fmt.lower(),
        resource_type="raw",
        max_retries=max_retries,
    )


def upload_chart_bytes(
    image_bytes: bytes,
    analysis_id: str,
    chart_name: str,
    app_config: Optional[Mapping[str, Any]] = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Upload a generated PNG chart image to the Cloudinary charts folder."""
    configure_cloudinary(app_config)
    folder = get_folder_for_asset("chart", "png")
    public_id = f"{analysis_id}_{chart_name}"
    return _upload_with_retries(
        source=image_bytes,
        folder=folder,
        public_id=public_id,
        fmt="png",
        resource_type="image",
        max_retries=max_retries,
    )


def delete_cloudinary_resource(
    public_id: str,
    resource_type: str = "raw",
    app_config: Optional[Mapping[str, Any]] = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Delete a resource from Cloudinary by public_id and resource_type with retries."""
    if not public_id:
        return {"result": "skipped"}

    configure_cloudinary(app_config)
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            res = cloudinary.uploader.destroy(
                public_id,
                resource_type=resource_type,
                invalidate=True,
            )
            status = res.get("result")
            if status in {"ok", "not found"}:
                return res
            raise CloudinaryServiceError(f"Unexpected Cloudinary destroy result for '{public_id}': {res}")
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Cloudinary delete attempt %d/%d failed for %s (%s): %s",
                attempt + 1,
                max_retries,
                public_id,
                resource_type,
                exc,
            )
            if attempt < max_retries - 1:
                time.sleep(0.2 * (attempt + 1))

    raise CloudinaryServiceError(f"Failed to delete Cloudinary resource '{public_id}': {last_exc}") from last_exc


def fetch_cloudinary_bytes(secure_url: str, timeout: int = 30) -> bytes:
    """Download file bytes from a stored Cloudinary secure_url."""
    if not secure_url or not secure_url.startswith("https://"):
        raise CloudinaryServiceError("Invalid Cloudinary secure URL.")
    try:
        with urllib.request.urlopen(secure_url, timeout=timeout) as resp:
            return resp.read()
    except Exception as exc:
        raise CloudinaryServiceError(f"Failed to retrieve file from Cloudinary: {exc}") from exc
