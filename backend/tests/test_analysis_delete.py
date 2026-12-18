"""Tests for DELETE /api/analysis/<analysis_id> covering completed, partial_failure, missing files, and errors."""

import json
import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config
from services.report_storage import REPORT_FILENAMES, save_analysis_state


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


def _create_analysis_record(
    reports_folder: Path,
    company: str,
    analysis_id: str,
    overall_status: str,
    files_to_create: tuple[tuple[str, str], ...],
) -> Path:
    company_dir = reports_folder / company
    analysis_dir = company_dir / f"analysis_{analysis_id}"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "analysis_id": analysis_id,
        "company": company,
        "created_at": "2026-12-16T12:17:00+00:00",
        "overall_status": overall_status,
        "dataset_filename": f"{company.lower()}_sample.csv",
        "forecast_horizon": 7,
        "pipelines": {
            "lstm": {"status": "completed", "progress": 100, "steps": {}},
            "research": {
                "status": "completed" if overall_status == "completed" else "failed",
                "progress": 100 if overall_status == "completed" else 0,
                "steps": {},
            },
            "combined": {
                "status": "completed" if overall_status == "completed" else "failed",
                "progress": 100 if overall_status == "completed" else 0,
                "steps": {},
            },
        },
        "reports": {
            "lstm": {"pdf": ("lstm", "pdf") in files_to_create, "json": ("lstm", "json") in files_to_create},
            "research": {"pdf": ("research", "pdf") in files_to_create, "json": ("research", "json") in files_to_create},
            "combined": {"pdf": ("combined", "pdf") in files_to_create, "json": ("combined", "json") in files_to_create},
        },
    }
    save_analysis_state(analysis_dir, state)

    for key in files_to_create:
        filename = REPORT_FILENAMES[key]
        target = analysis_dir / filename
        if key[1] == "pdf":
            target.write_bytes(b"%PDF-1.4\n%test\n")
        else:
            target.write_text(json.dumps({"company": company, "analysis_id": analysis_id}), encoding="utf-8")

    return analysis_dir


def test_delete_completed_analysis_preserves_other_records(client):
    test_client, cfg = client

    target_dir = _create_analysis_record(
        cfg.REPORTS_FOLDER,
        "lalitha_jewellery",
        "20261216T121700_comp01",
        "completed",
        tuple(REPORT_FILENAMES.keys()),
    )
    unrelated_dir = _create_analysis_record(
        cfg.REPORTS_FOLDER,
        "lalitha_jewellery",
        "20261216T114700_keep01",
        "completed",
        tuple(REPORT_FILENAMES.keys()),
    )

    resp = test_client.delete("/api/analysis/20261216T121700_comp01")
    assert resp.status_code == 200
    assert resp.get_json()["analysis_id"] == "20261216T121700_comp01"
    assert not target_dir.exists()

    # Unrelated record and its Load/download endpoints remain intact
    assert unrelated_dir.exists()
    list_resp = test_client.get("/api/analysis/list")
    assert list_resp.status_code == 200
    ids = [r["analysis_id"] for r in list_resp.get_json()["analyses"]]
    assert ids == ["20261216T114700_keep01"]

    load_resp = test_client.get("/api/analysis/status/20261216T114700_keep01")
    assert load_resp.status_code == 200
    pdf_resp = test_client.get("/api/reports/20261216T114700_keep01/lstm/pdf")
    assert pdf_resp.status_code == 200


def test_delete_partial_failure_with_missing_report_files(client):
    test_client, cfg = client

    partial_dir = _create_analysis_record(
        cfg.REPORTS_FOLDER,
        "lalitha_jewellery",
        "20261216T111800_part01",
        "partial_failure",
        (("lstm", "json"),),  # Missing lstm.pdf, research.*, combined.*
    )

    resp = test_client.delete("/api/analysis/20261216T111800_part01")
    assert resp.status_code == 200
    assert not partial_dir.exists()


def test_delete_handles_readonly_files(client):
    test_client, cfg = client

    target_dir = _create_analysis_record(
        cfg.REPORTS_FOLDER,
        "Tata_Steel",
        "20261215T124400_ro0001",
        "completed",
        (("lstm", "pdf"), ("lstm", "json")),
    )
    pdf_path = target_dir / REPORT_FILENAMES[("lstm", "pdf")]
    os.chmod(pdf_path, stat.S_IREAD)

    resp = test_client.delete("/api/analysis/20261215T124400_ro0001")
    assert resp.status_code == 200
    assert not target_dir.exists()


def test_delete_nonexistent_and_invalid_analysis_id(client):
    test_client, _cfg = client

    not_found = test_client.delete("/api/analysis/20261216T000000_missing")
    assert not_found.status_code == 404

    invalid = test_client.delete("/api/analysis/..%2Fbad")
    assert invalid.status_code in (400, 404)


def test_delete_unexpected_error_returns_500_without_hiding(client):
    test_client, cfg = client

    _create_analysis_record(
        cfg.REPORTS_FOLDER,
        "Tata_Steel",
        "20261215T124400_err001",
        "completed",
        (("lstm", "json"),),
    )

    with patch("routes.analysis_routes.delete_analysis_by_id", side_effect=PermissionError("Simulated lock")):
        resp = test_client.delete("/api/analysis/20261215T124400_err001")

    assert resp.status_code == 500
    assert "Failed to delete analysis run" in resp.get_json()["error"]
