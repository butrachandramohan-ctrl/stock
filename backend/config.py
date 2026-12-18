"""Application configuration for Tata Steel Market Intelligence Platform (Step 1)."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BASE_DIR / ".env")
os.environ.setdefault("KERAS_HOME", str((BASE_DIR / "models" / ".keras").resolve()))


class Config:
    """Base configuration."""

    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    # File storage (kept strictly separate)
    UPLOAD_FOLDER = Path(os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploads"))).resolve()
    PROCESSED_FOLDER = Path(os.getenv("PROCESSED_FOLDER", str(BASE_DIR / "processed"))).resolve()
    MODELS_FOLDER = Path(os.getenv("MODELS_FOLDER", str(BASE_DIR / "models"))).resolve()
    INTELLIGENCE_FOLDER = Path(os.getenv("INTELLIGENCE_FOLDER", str(PROCESSED_FOLDER / "intelligence"))).resolve()
    PROFILES_FOLDER = Path(os.getenv("PROFILES_FOLDER", str(PROCESSED_FOLDER / "profiles"))).resolve()
    REPORTS_FOLDER = Path(os.getenv("REPORTS_FOLDER", str(BASE_DIR / "reports"))).resolve()
    ANALYSIS_DB_PATH = Path(os.getenv("ANALYSIS_DB_PATH", str(PROCESSED_FOLDER / "analysis_history.db"))).resolve()
    STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    # Upload limits (default 50 MB)
    MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024
    ALLOWED_EXTENSIONS = {"csv"}

    # Domain defaults & supported companies catalog
    COMPANY_NAME = "Tata Steel"
    COMPANY_SYMBOL = "TATASTEEL"
    SUPPORTED_COMPANIES = {
        "Tata Steel": "TATASTEEL",
        "Reliance Industries": "RELIANCE",
        "Jio Financial Services": "JIOFIN",
    }

    # Schema definitions
    REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
    OPTIONAL_COLUMNS = ["Adj Close"]

    # Step 2: Upgraded Stacked LSTM Default Configuration
    DEFAULT_MODEL_CONFIG = {
        "features": [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Daily_Return",
            "Price_Change",
            "SMA_20",
            "SMA_50",
            "EMA_20",
            "RSI_14",
            "MACD",
            "BB_Upper",
            "BB_Lower",
            "Rolling_Vol_20",
        ],
        "target_column": "Close",
        "lookback_window": 60,
        "forecast_horizon": 7,
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001,
        "loss": "huber",
        "lstm_units_1": 128,
        "lstm_units_2": 64,
        "dropout_rate": 0.2,
        "dense_units": 32,
        "random_seed": 42,
    }

    # Step 3: Google Gemini API Configuration (backend-only)
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "90"))
    INTELLIGENCE_CACHE_TTL_MINUTES = int(os.getenv("INTELLIGENCE_CACHE_TTL_MINUTES", "60"))

    # Cloudinary Storage Configuration (backend-only)
    CLOUDINARY_CLOUD_NAME = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    CLOUDINARY_API_KEY = os.getenv("CLOUDINARY_API_KEY", "").strip()
    CLOUDINARY_API_SECRET = os.getenv("CLOUDINARY_API_SECRET", "").strip()
    CLOUDINARY_ENABLED = bool(CLOUDINARY_CLOUD_NAME and CLOUDINARY_API_KEY and CLOUDINARY_API_SECRET)

    # Frontend directory
    FRONTEND_FOLDER = (PROJECT_ROOT / "frontend").resolve()
