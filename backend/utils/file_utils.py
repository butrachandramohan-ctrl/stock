"""Safe file handling, validation, and state persistence utilities."""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Tuple


ALLOWED_EXTENSIONS = {"csv"}


def allowed_file(filename: str) -> bool:
    """Return True if filename has a .csv extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower().strip()
    return ext in ALLOWED_EXTENSIONS


def sanitize_display_filename(filename: str) -> str:
    """Strip directory components and unsafe characters for display."""
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name or "uploaded.csv"


def generate_safe_filename(original_filename: str, prefix: str = "tatasteel") -> Tuple[str, str]:
    """Generate a unique dataset_id and safe server-side CSV filename."""
    dataset_id = uuid.uuid4().hex[:12]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_filename = f"{prefix}_{timestamp}_{dataset_id}.csv"
    return dataset_id, safe_filename


def resolve_safe_path(directory: Path, filename: str) -> Path:
    """Resolve a filename inside directory, blocking path traversal."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid filename.")
    base = directory.resolve()
    target = (base / filename).resolve()
    if target.parent != base:
        raise ValueError("Path traversal detected.")
    return target


def validate_csv_content(file_path: Path) -> Tuple[bool, Optional[str]]:
    """Verify file is non-empty, decodable text, and looks like CSV data."""
    if not file_path.exists() or not file_path.is_file():
        return False, "Uploaded file could not be found."

    size = file_path.stat().st_size
    if size == 0:
        return False, "Uploaded CSV file is empty (0 bytes)."

    with open(file_path, "rb") as f:
        sample = f.read(8192)

    if b"\x00" in sample:
        return False, "File appears to be binary rather than a valid CSV text file."

    decoded = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded = sample.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        return False, "File encoding is not supported. Please upload a UTF-8 or Latin-1 CSV file."

    lines = [line for line in decoded.splitlines() if line.strip()]
    if not lines:
        return False, "Uploaded CSV file contains no readable rows."

    if "," not in lines[0] and ";" not in lines[0] and "\t" not in lines[0]:
        return False, "File header does not appear to be delimiter-separated CSV."

    return True, None


def get_file_size_bytes(file_path: Path) -> int:
    """Return file size in bytes."""
    return file_path.stat().st_size if file_path.exists() else 0


def load_state(state_file: Path) -> dict[str, Any]:
    """Load persisted dataset state JSON, or return empty state."""
    if not state_file.exists():
        return {}
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_state(state_file: Path, state: dict[str, Any]) -> None:
    """Persist dataset state JSON atomically."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = state_file.with_suffix(".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)
    tmp_file.replace(state_file)
