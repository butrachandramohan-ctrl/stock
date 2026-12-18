"""Validation and persistence for user-submitted company profiles linked to dataset_id."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from utils.file_utils import load_state, save_state

REQUIRED_PROFILE_FIELDS = [
    ("company_name", "Company name"),
    ("industry", "Industry / business sector"),
    ("company_description", "Company description"),
]


def _safe_dataset_id(dataset_id: str) -> str:
    if not dataset_id or not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", dataset_id):
        raise ValueError("Invalid dataset_id format.")
    return dataset_id


def validate_company_profile_payload(payload: Any) -> tuple[dict[str, Any], list[str]]:
    """Validate required and optional company profile fields."""
    if not isinstance(payload, dict):
        return {}, ["Company profile must be a JSON object."]

    errors: list[str] = []
    cleaned: dict[str, Any] = {}

    for key, label in REQUIRED_PROFILE_FIELDS:
        val = str(payload.get(key) or "").strip()
        if not val:
            errors.append(f"{label} ({key}) is required.")
        cleaned[key] = val

    if cleaned.get("ticker"):
        cleaned["ticker"] = cleaned["ticker"].upper()

    # Optional fields
    cleaned["ticker"] = str(payload.get("ticker") or "").strip().upper()
    cleaned["exchange"] = str(payload.get("exchange") or "").strip().upper()
    cleaned["bse_code"] = str(payload.get("bse_code") or "").strip()
    cleaned["website"] = str(payload.get("website") or "").strip()
    cleaned["country"] = str(payload.get("country") or "").strip()
    cleaned["products_services"] = str(payload.get("products_services") or "").strip()
    cleaned["research_instructions"] = str(payload.get("research_instructions") or "").strip()

    if cleaned["website"]:
        parsed = urlparse(cleaned["website"])
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            errors.append("Official company website must be a valid http:// or https:// URL.")

    return cleaned, errors


def get_profile_path(profiles_folder: Path, dataset_id: str) -> Path:
    """Resolve safe profile JSON path for a dataset_id."""
    safe_id = _safe_dataset_id(dataset_id)
    base = profiles_folder.resolve()
    target = (base / f"profile_{safe_id}.json").resolve()
    if target.parent != base:
        raise ValueError("Invalid profile path.")
    return target


def save_company_profile(
    profiles_folder: Path,
    state_file: Path,
    dataset_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate and save a company profile associated with dataset_id."""
    state = load_state(state_file)
    if not state or state.get("dataset_id") != dataset_id:
        raise FileNotFoundError(f"Uploaded dataset '{dataset_id}' not found.")

    cleaned, errors = validate_company_profile_payload(payload)
    if errors:
        raise ValueError(" ".join(errors))

    now_iso = datetime.now(timezone.utc).isoformat()
    profile = {
        "dataset_id": dataset_id,
        **cleaned,
        "updated_at": now_iso,
    }

    profiles_folder.mkdir(parents=True, exist_ok=True)
    profile_path = get_profile_path(profiles_folder, dataset_id)
    tmp_path = profile_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str)
    tmp_path.replace(profile_path)

    # Sync active dataset state
    state["company"] = profile["company_name"]
    state["company_name"] = profile["company_name"]
    state["ticker"] = profile["ticker"]
    state["symbol"] = profile["ticker"]
    state["company_profile"] = profile
    save_state(state_file, state)

    return profile


def load_company_profile(profiles_folder: Path, dataset_id: str) -> Optional[dict[str, Any]]:
    """Load saved company profile for dataset_id, or return None."""
    try:
        profile_path = get_profile_path(profiles_folder, dataset_id)
    except ValueError:
        return None
    if not profile_path.exists():
        return None
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
