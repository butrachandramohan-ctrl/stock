"""Company- and dataset-scoped artifact persistence for LSTM models and scalers."""

import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import Any, Optional

MODEL_FILENAME = "lstm_model.keras"
SCALER_FILENAME = "scaler.pkl"
METADATA_FILENAME = "model_metadata.json"
PREDICTION_HISTORY_FILENAME = "prediction_history.json"


def _safe_segment(val: Optional[str]) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (val or "").strip()).strip("_") or "default"


def resolve_model_dir(
    models_folder: Path,
    dataset_id: Optional[str] = None,
    company_name: Optional[str] = None,
    ticker: Optional[str] = None,
) -> Path:
    """Resolve an isolated directory per company, ticker, and dataset_id."""
    base = models_folder.resolve()
    if not dataset_id:
        return base
    folder_name = f"model_{_safe_segment(company_name)}_{_safe_segment(ticker)}_{_safe_segment(dataset_id)}"
    target = (base / folder_name).resolve()
    if target.parent != base:
        raise ValueError("Invalid model directory path.")
    return target


def compute_dataset_fingerprint(file_path: Path, dataset_id: str) -> str:
    """Compute a deterministic SHA-256 fingerprint for a cleaned dataset file and ID."""
    hasher = hashlib.sha256()
    hasher.update(dataset_id.encode("utf-8"))
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def save_model_artifacts(
    model_dir: Path,
    scaler: Any,
    metadata: dict[str, Any],
    model: Any = None,
) -> None:
    """Persist scaler, metadata, and optionally the Keras model in model_dir."""
    model_dir.mkdir(parents=True, exist_ok=True)

    if model is not None:
        model.save(model_dir / MODEL_FILENAME)

    with open(model_dir / SCALER_FILENAME, "wb") as f:
        pickle.dump(scaler, f)

    tmp_meta = (model_dir / METADATA_FILENAME).with_suffix(".tmp")
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    tmp_meta.replace(model_dir / METADATA_FILENAME)


def load_model_metadata(model_dir: Path) -> Optional[dict[str, Any]]:
    """Load saved model metadata JSON if present."""
    meta_path = model_dir / METADATA_FILENAME
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def load_model_and_scaler(
    model_dir: Path,
    expected_fingerprint: Optional[str] = None,
    expected_company: Optional[str] = None,
    expected_ticker: Optional[str] = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load saved Keras model, fitted scaler, and metadata, enforcing company & dataset isolation."""
    model_path = model_dir / MODEL_FILENAME
    scaler_path = model_dir / SCALER_FILENAME
    metadata = load_model_metadata(model_dir)

    if not model_path.exists() or not scaler_path.exists() or not metadata:
        raise FileNotFoundError("No trained LSTM model artifacts found for this company dataset. Please train the model first.")

    if expected_fingerprint and metadata.get("dataset_fingerprint") != expected_fingerprint:
        raise ValueError(
            "Saved model artifacts belong to a different or updated dataset. Please retrain the LSTM model."
        )

    if expected_company and metadata.get("company_name") and metadata.get("company_name") != expected_company:
        raise ValueError(
            f"Model company mismatch: model belongs to '{metadata.get('company_name')}', expected '{expected_company}'."
        )

    if expected_ticker and metadata.get("ticker") and metadata.get("ticker") != expected_ticker:
        raise ValueError(
            f"Model ticker mismatch: model belongs to '{metadata.get('ticker')}', expected '{expected_ticker}'."
        )

    from tensorflow.keras.models import load_model

    model = load_model(model_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    return model, scaler, metadata


def append_prediction_history(model_dir: Path, entry: dict[str, Any], max_entries: int = 25) -> None:
    """Append a forecast run summary to prediction history."""
    model_dir.mkdir(parents=True, exist_ok=True)
    hist_path = model_dir / PREDICTION_HISTORY_FILENAME
    history = load_prediction_history(model_dir)
    history.insert(0, entry)
    history = history[:max_entries]
    tmp_path = hist_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=str)
    tmp_path.replace(hist_path)


def load_prediction_history(model_dir: Path) -> list[dict[str, Any]]:
    """Load saved forecast history list."""
    hist_path = model_dir / PREDICTION_HISTORY_FILENAME
    if not hist_path.exists():
        return []
    try:
        with open(hist_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []
