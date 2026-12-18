"""Tests for analysis status tracking, persistence, 404 handling, and stale-run recovery."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config
from services.report_storage import save_analysis_state


@pytest.fixture()
def client(tmp_path):
    class TestConfig(Config):
        TESTING = True
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODELS_FOLDER = tmp_path / "models"
        INTELLIGENCE_FOLDER = tmp_path / "intelligence"
        PROFILES_FOLDER = PROCESSED_FOLDER / "profiles"
        REPORTS_FOLDER = tmp_path / "reports"
        STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    app = create_app(TestConfig)
    with app.test_client() as test_client:
        yield test_client, TestConfig


def test_status_returns_structured_404_for_unknown_id(client):
    test_client, _cfg = client
    resp = test_client.get("/api/analysis/status/20261218T000000_unknown")
    assert resp.status_code == 404
    data = resp.get_json()
    assert data is not None
    assert "not found" in data["error"].lower()


def test_status_returns_persistent_tracking_fields(client):
    test_client, cfg = client
    aid = "20261218T160000_track1"
    adir = cfg.REPORTS_FOLDER / "lalitha_jewellery" / f"analysis_{aid}"
    adir.mkdir(parents=True, exist_ok=True)
    save_analysis_state(
        adir,
        {
            "analysis_id": aid,
            "company": "Lalitha Jewellery",
            "company_id": "Lalitha_Jewellery",
            "dataset_id": "ds_lalitha_01",
            "overall_status": "completed",
            "current_stage": "completed",
            "progress_percent": 100,
            "error": None,
            "created_at": "2026-12-18T10:00:00+00:00",
            "updated_at": "2026-12-18T10:02:00+00:00",
            "completed_at": "2026-12-18T10:02:00+00:00",
            "forecast_horizon": 7,
            "pipelines": {"lstm": {"status": "completed"}, "research": {"status": "completed"}, "combined": {"status": "completed"}},
            "reports": {"lstm": {"ready": True}, "research": {"ready": True}, "combined": {"ready": True}},
        },
    )

    resp = test_client.get(f"/api/analysis/status/{aid}")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["analysis_id"] == aid
    assert body["company_id"] == "Lalitha_Jewellery"
    assert body["dataset_id"] == "ds_lalitha_01"
    assert body["overall_status"] == "completed"
    assert body["current_stage"] == "completed"
    assert body["progress_percent"] == 100
    assert body["updated_at"] is not None
    assert body["completed_at"] is not None


def test_stale_running_analysis_recovers_after_worker_restart(client):
    test_client, cfg = client
    aid = "20261218T150000_stale1"
    adir = cfg.REPORTS_FOLDER / "lalitha_jewellery" / f"analysis_{aid}"
    adir.mkdir(parents=True, exist_ok=True)
    stale_time = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    save_analysis_state(
        adir,
        {
            "analysis_id": aid,
            "company": "Lalitha Jewellery",
            "overall_status": "running",
            "current_stage": "lstm.model_training",
            "progress_percent": 33,
            "created_at": stale_time,
            "updated_at": stale_time,
            "forecast_horizon": 7,
            "pipelines": {
                "lstm": {"status": "running", "progress_percent": 33},
                "research": {"status": "running", "progress_percent": 50},
                "combined": {"status": "pending", "progress_percent": 0},
            },
            "reports": {},
        },
    )

    resp = test_client.get(f"/api/analysis/status/{aid}")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["overall_status"] == "failed"
    assert body["current_stage"] == "failed"
    assert "server restart" in body["error"].lower()
    assert body["pipelines"]["lstm"]["status"] == "failed"
    assert body["pipelines"]["research"]["status"] == "failed"
