"""Structured storage and retrieval for automated analysis runs and reports."""

import json
import os
import re
import shutil
import stat
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional

from services.cloudinary_service import (
    delete_cloudinary_resource,
    is_cloudinary_configured,
)

REPORT_FILENAMES = {
    ("lstm", "pdf"): "lstm_prediction_report.pdf",
    ("lstm", "json"): "lstm_prediction_report.json",
    ("research", "pdf"): "company_research_report.pdf",
    ("research", "json"): "company_research_report.json",
    ("combined", "pdf"): "combined_intelligence_report.pdf",
    ("combined", "json"): "combined_intelligence_report.json",
}

ANALYSIS_STATE_FILE = "analysis_state.json"


def sanitize_company_dir(company: str) -> str:
    """Convert company name into a safe directory segment (e.g. Tata_Steel)."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", (company or "Tata_Steel").strip()).strip("_")
    return cleaned or "Tata_Steel"


def validate_analysis_id(analysis_id: str) -> str:
    """Validate analysis_id format to prevent path traversal."""
    if not analysis_id or not re.fullmatch(r"[A-Za-z0-9_-]{6,48}", analysis_id):
        raise ValueError("Invalid analysis_id format.")
    return analysis_id


def get_analysis_dir(reports_folder: Path, company: str, analysis_id: str) -> Path:
    """Resolve the directory for a specific analysis run safely."""
    safe_id = validate_analysis_id(analysis_id)
    company_dir = (reports_folder / sanitize_company_dir(company)).resolve()
    target = (company_dir / f"analysis_{safe_id}").resolve()
    if target.parent != company_dir:
        raise ValueError("Invalid analysis directory path.")
    return target


def save_analysis_state(analysis_dir: Path, state: dict[str, Any]) -> None:
    """Atomically persist analysis run state JSON (Windows-safe with unique temp file & retry)."""
    analysis_dir.mkdir(parents=True, exist_ok=True)
    state_path = analysis_dir / ANALYSIS_STATE_FILE
    tmp_path = analysis_dir / f"analysis_state.{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)

    for attempt in range(6):
        try:
            tmp_path.replace(state_path)
            return
        except PermissionError:
            if attempt == 5:
                tmp_path.unlink(missing_ok=True)
                raise
            time.sleep(0.025)


def load_analysis_state(reports_folder: Path, company: str, analysis_id: str) -> Optional[dict[str, Any]]:
    """Load an analysis run's persisted state JSON if it exists."""
    analysis_dir = get_analysis_dir(reports_folder, company, analysis_id)
    state_path = analysis_dir / ANALYSIS_STATE_FILE
    if not state_path.exists():
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def find_analysis_dir_by_id(reports_folder: Path, analysis_id: str) -> Optional[Path]:
    """Locate an analysis directory across company folders by analysis_id."""
    safe_id = validate_analysis_id(analysis_id)
    if not reports_folder.exists():
        return None
    target_name = f"analysis_{safe_id}"
    for company_dir in reports_folder.iterdir():
        if not company_dir.is_dir():
            continue
        candidate = (company_dir / target_name).resolve()
        if candidate.exists() and candidate.is_dir() and candidate.parent == company_dir.resolve():
            return candidate
    return None


def resolve_report_file(reports_folder: Path, analysis_id: str, report_type: str, fmt: str) -> Path:
    """Resolve and validate a downloadable report file path for an analysis_id."""
    key = (report_type.lower(), fmt.lower())
    if key not in REPORT_FILENAMES:
        raise ValueError("Unsupported report type or format.")

    analysis_dir = find_analysis_dir_by_id(reports_folder, analysis_id)
    if not analysis_dir:
        raise FileNotFoundError(f"Analysis '{analysis_id}' not found.")

    filename = REPORT_FILENAMES[key]
    target = (analysis_dir / filename).resolve()
    if target.parent != analysis_dir.resolve() or not target.exists():
        raise FileNotFoundError(f"Report '{filename}' has not been generated for analysis '{analysis_id}'.")
    return target


def list_all_analyses(reports_folder: Path) -> list[dict[str, Any]]:
    """List all saved analysis runs ordered newest-first."""
    if not reports_folder.exists():
        return []
    runs: list[dict[str, Any]] = []
    for company_dir in reports_folder.iterdir():
        if not company_dir.is_dir():
            continue
        for run_dir in company_dir.iterdir():
            if not run_dir.is_dir() or not run_dir.name.startswith("analysis_"):
                continue
            state_path = run_dir / ANALYSIS_STATE_FILE
            if not state_path.exists():
                continue
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                runs.append(
                    {
                        "analysis_id": data.get("analysis_id"),
                        "company": data.get("company"),
                        "created_at": data.get("created_at"),
                        "overall_status": data.get("overall_status"),
                        "dataset_filename": data.get("dataset_filename"),
                        "forecast_horizon": data.get("forecast_horizon"),
                        "reports": data.get("reports", {}),
                    }
                )
            except (json.JSONDecodeError, OSError):
                continue
    runs.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return runs


def _handle_remove_readonly(func, path: str, exc: BaseException) -> None:
    """Clear read-only attribute on Windows and retry the failed filesystem removal."""
    if isinstance(exc, PermissionError):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
            return
        except OSError:
            pass
    raise exc


def collect_cloudinary_assets(state: Optional[dict[str, Any]]) -> list[tuple[str, str]]:
    """Extract unique (public_id, resource_type) pairs stored on an analysis state."""
    if not isinstance(state, dict):
        return []
    seen: set[tuple[str, str]] = set()
    assets: list[tuple[str, str]] = []

    for item in state.get("cloudinary_assets", []) or []:
        if isinstance(item, dict) and item.get("public_id"):
            pair = (str(item["public_id"]), str(item.get("resource_type") or "raw"))
            if pair not in seen:
                seen.add(pair)
                assets.append(pair)

    for rep in (state.get("reports") or {}).values():
        if not isinstance(rep, dict):
            continue
        cloud_meta = rep.get("cloudinary")
        if not isinstance(cloud_meta, dict):
            continue
        for fmt_meta in cloud_meta.values():
            if isinstance(fmt_meta, dict) and fmt_meta.get("public_id"):
                pair = (str(fmt_meta["public_id"]), str(fmt_meta.get("resource_type") or "raw"))
                if pair not in seen:
                    seen.add(pair)
                    assets.append(pair)

    return assets


def delete_analysis_by_id(
    reports_folder: Path,
    analysis_id: str,
    app_config: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Safely delete an analysis run's Cloudinary assets, local report files, and directory."""
    safe_id = validate_analysis_id(analysis_id)
    analysis_dir = find_analysis_dir_by_id(reports_folder, safe_id)
    if not analysis_dir or not analysis_dir.exists():
        raise FileNotFoundError(f"Analysis '{safe_id}' not found.")

    resolved_reports = reports_folder.resolve()
    resolved_dir = analysis_dir.resolve()
    if resolved_dir.name != f"analysis_{safe_id}" or resolved_dir.parent.parent != resolved_reports:
        raise ValueError("Invalid analysis directory path.")

    # Load state before local removal to identify all associated Cloudinary assets.
    state_data: Optional[dict[str, Any]] = None
    state_path = resolved_dir / ANALYSIS_STATE_FILE
    if state_path.exists():
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state_data = json.load(f)
        except (json.JSONDecodeError, OSError):
            state_data = None

    cloud_assets = collect_cloudinary_assets(state_data)
    if cloud_assets and is_cloudinary_configured(app_config):
        for public_id, resource_type in cloud_assets:
            delete_cloudinary_resource(
                public_id=public_id,
                resource_type=resource_type,
                app_config=app_config,
            )

    # Remove expected report and state files first (missing files are ignored).
    for filename in (*REPORT_FILENAMES.values(), ANALYSIS_STATE_FILE):
        target = resolved_dir / filename
        if target.exists():
            try:
                target.unlink(missing_ok=True)
            except PermissionError:
                os.chmod(target, stat.S_IWRITE)
                target.unlink(missing_ok=True)

    # Remove the directory tree with Windows-safe retries for transient file/folder locks.
    for attempt in range(6):
        if not resolved_dir.exists():
            return resolved_dir
        try:
            shutil.rmtree(resolved_dir, onexc=_handle_remove_readonly)
            return resolved_dir
        except (PermissionError, OSError):
            if attempt == 5:
                raise
            time.sleep(0.05)

    return resolved_dir
