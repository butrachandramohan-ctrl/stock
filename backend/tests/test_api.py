"""End-to-end API and service tests for Tata Steel Market Intelligence (Step 1)."""

import io
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config


@pytest.fixture()
def client(tmp_path):
    """Create a Flask test client with isolated upload and processed folders."""

    class TestConfig(Config):
        TESTING = True
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    app = create_app(TestConfig)
    with app.test_client() as test_client:
        yield test_client, TestConfig


def test_health_and_empty_state(client):
    test_client, _ = client
    res = test_client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["company"] == "Tata Steel"
    assert data["has_dataset"] is False

    sum_res = test_client.get("/api/dataset/summary")
    assert sum_res.status_code == 200
    assert sum_res.get_json()["has_dataset"] is False


def test_reject_invalid_uploads(client):
    test_client, _ = client

    # Non-CSV extension
    res = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400

    # Empty CSV
    res = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b""), "empty.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_full_workflow_with_anomalies_and_preprocessing(client):
    test_client, cfg = client

    # Unsorted CSV with duplicate row, missing Close, and OHLC violation
    csv_bytes = (
        "Date,Open Price,High Price,Low Price,Close Price,Total Traded Quantity\n"
        "2024-01-03,132.0,136.0,131.0,135.0,1200000\n"
        "2024-01-01,130.0,133.0,129.0,131.5,1000000\n"
        "2024-01-01,130.0,133.0,129.0,131.5,1000000\n"
        "2024-01-02,131.5,134.0,130.0,,1100000\n"
        "2024-01-04,135.0,133.0,134.0,134.5,1300000\n"
    ).encode("utf-8")

    # 1. Upload
    up_res = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(csv_bytes), "tatasteel.csv")},
        content_type="multipart/form-data",
    )
    assert up_res.status_code == 201
    up_data = up_res.get_json()
    assert up_data["needs_column_mapping"] is False
    assert up_data["validation"]["checks"]["exact_duplicates"] == 1
    assert up_data["validation"]["checks"]["total_missing_values"] == 1
    assert up_data["validation"]["checks"]["ohlc_consistency"]["total_violating_rows"] == 1

    # 2. Preprocess with forward fill
    prep_res = test_client.post(
        "/api/dataset/preprocess",
        json={"missing_method": "ffill", "remove_duplicates": True, "sort_ascending": True},
    )
    assert prep_res.status_code == 200
    prep_data = prep_res.get_json()
    assert prep_data["status"] == "processed"
    assert prep_data["preprocessing_report"]["duplicates_removed"] == 1
    assert prep_data["preprocessing_report"]["missing_values_after"] == 0
    assert prep_data["preprocessing_report"]["normalization_applied"] is False

    # 3. Verify original and processed files are stored separately
    assert len(list(cfg.UPLOAD_FOLDER.glob("*.csv"))) == 1
    assert len(list(cfg.PROCESSED_FOLDER.glob("cleaned_*.csv"))) == 1

    # 4. Summary, Preview, and Chart Data
    sum_res = test_client.get("/api/dataset/summary")
    assert sum_res.status_code == 200
    sum_data = sum_res.get_json()
    assert sum_data["has_dataset"] is True
    assert sum_data["source"] == "processed"
    assert sum_data["summary"]["overview"]["total_records"] == 4
    assert sum_data["summary"]["overview"]["start_date"] == "2024-01-01"
    assert sum_data["summary"]["overview"]["end_date"] == "2024-01-04"

    prev_res = test_client.get("/api/dataset/preview?limit=2&offset=0")
    assert prev_res.status_code == 200
    prev_data = prev_res.get_json()
    assert len(prev_data["rows"]) == 2
    assert prev_data["rows"][0]["Date"] == "2024-01-01"

    chart_res = test_client.get("/api/dataset/chart-data")
    assert chart_res.status_code == 200
    chart_data = chart_res.get_json()
    assert chart_data["labels"] == ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    # Forward-filled Close for 2024-01-02 should equal 2024-01-01 Close (131.5), NOT future 135.0
    assert chart_data["close"][1] == 131.5


def test_ambiguous_or_missing_columns_requires_mapping(client):
    test_client, _ = client

    csv_bytes = (
        "Trading_Day,O,H,L,C,V\n"
        "2024-01-01,130,133,129,131,1000\n"
        "2024-01-02,131,135,130,134,1200\n"
    ).encode("utf-8")

    up_res = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(csv_bytes), "custom_headers.csv")},
        content_type="multipart/form-data",
    )
    assert up_res.status_code == 201
    up_data = up_res.get_json()
    assert up_data["needs_column_mapping"] is True
    assert up_data["status"] == "awaiting_mapping"

    # Provide manual mapping
    val_res = test_client.post(
        "/api/dataset/validate",
        json={
            "column_mapping": {
                "Date": "Trading_Day",
                "Open": "O",
                "High": "H",
                "Low": "L",
                "Close": "C",
                "Volume": "V",
            }
        },
    )
    assert val_res.status_code == 200
    val_data = val_res.get_json()
    assert val_data["status"] == "validated"
    assert val_data["validation"]["is_valid"] is True
