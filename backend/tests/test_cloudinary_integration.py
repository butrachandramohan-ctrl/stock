"""Tests for Cloudinary storage integration: upload, retrieval, retries, and deletion."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config
from services.automated_analysis_service import _upload_report_artifacts
from services.cloudinary_service import (
    CloudinaryServiceError,
    delete_cloudinary_resource,
    get_folder_for_asset,
    upload_chart_bytes,
    upload_report_file,
)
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
        CLOUDINARY_CLOUD_NAME = "test-cloud"
        CLOUDINARY_API_KEY = "test-key"
        CLOUDINARY_API_SECRET = "test-secret"
        CLOUDINARY_ENABLED = True

    app = create_app(TestConfig)
    with app.test_client() as test_client:
        yield test_client, TestConfig


def test_folder_mapping_matches_spec():
    assert get_folder_for_asset("lstm", "pdf") == "stock-intelligence/lstm-reports"
    assert get_folder_for_asset("research", "pdf") == "stock-intelligence/research-reports"
    assert get_folder_for_asset("combined", "pdf") == "stock-intelligence/combined-reports"
    assert get_folder_for_asset("lstm", "json") == "stock-intelligence/json-reports"
    assert get_folder_for_asset("research", "json") == "stock-intelligence/json-reports"
    assert get_folder_for_asset("combined", "json") == "stock-intelligence/json-reports"
    assert get_folder_for_asset("chart", "png") == "stock-intelligence/charts"


def test_pdf_json_and_chart_upload_with_retry(tmp_path):
    pdf_file = tmp_path / "lstm_prediction_report.pdf"
    json_file = tmp_path / "lstm_prediction_report.json"
    pdf_file.write_bytes(b"%PDF-1.4\n%mock\n")
    json_file.write_text('{"ok": true}', encoding="utf-8")

    cfg = {
        "CLOUDINARY_CLOUD_NAME": "test-cloud",
        "CLOUDINARY_API_KEY": "test-key",
        "CLOUDINARY_API_SECRET": "test-secret",
    }

    calls = {"count": 0}

    def flaky_upload(source, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ConnectionError("Transient network timeout")
        folder = kwargs["folder"]
        pid = kwargs["public_id"]
        return {
            "public_id": f"{folder}/{pid}",
            "secure_url": f"https://res.cloudinary.com/test-cloud/{kwargs['resource_type']}/upload/{folder}/{pid}",
            "resource_type": kwargs["resource_type"],
            "format": "png" if kwargs["resource_type"] == "image" else pid.split("_")[-1],
            "bytes": 128,
        }

    with patch("services.cloudinary_service.cloudinary.uploader.upload", side_effect=flaky_upload):
        pdf_meta = upload_report_file(pdf_file, "run_001", "lstm", "pdf", app_config=cfg)
        json_meta = upload_report_file(json_file, "run_001", "lstm", "json", app_config=cfg)
        chart_meta = upload_chart_bytes(b"\x89PNG\r\n\x1a\n", "run_001", "actual_vs_predicted", app_config=cfg)

    assert calls["count"] == 4  # 1 retry + 3 uploads
    assert pdf_meta["public_id"] == "stock-intelligence/lstm-reports/run_001_lstm_pdf"
    assert pdf_meta["resource_type"] == "raw"
    assert json_meta["public_id"] == "stock-intelligence/json-reports/run_001_lstm_json"
    assert chart_meta["public_id"] == "stock-intelligence/charts/run_001_actual_vs_predicted"
    assert chart_meta["resource_type"] == "image"


def test_upload_failure_after_retries_records_error_without_crashing(tmp_path):
    analysis_dir = tmp_path / "analysis_run_fail"
    analysis_dir.mkdir(parents=True)
    pdf_path = analysis_dir / "company_research_report.pdf"
    json_path = analysis_dir / "company_research_report.json"
    pdf_path.write_bytes(b"%PDF-1.4\n")
    json_path.write_text('{"ok": true}', encoding="utf-8")

    state = {
        "analysis_id": "run_fail",
        "company": "Tata Steel",
        "ticker": "TATASTEEL",
        "overall_status": "running",
    }
    cfg = {
        "CLOUDINARY_CLOUD_NAME": "test-cloud",
        "CLOUDINARY_API_KEY": "test-key",
        "CLOUDINARY_API_SECRET": "test-secret",
    }

    with patch("services.cloudinary_service.cloudinary.uploader.upload", side_effect=RuntimeError("API down")):
        uploaded, err = _upload_report_artifacts(analysis_dir, state, "research", pdf_path, json_path, cfg)

    assert uploaded == {}
    assert err is not None
    assert "Cloudinary upload failed" in err


def test_download_retrieves_from_cloudinary_when_local_missing_and_preserves_old_reports(client):
    test_client, cfg = client

    for idx, aid in enumerate(("20261218T100000_old001", "20261218T110000_new002")):
        adir = cfg.REPORTS_FOLDER / "Tata_Steel" / f"analysis_{aid}"
        adir.mkdir(parents=True, exist_ok=True)
        state = {
            "analysis_id": aid,
            "company": "Tata Steel",
            "ticker": "TATASTEEL",
            "created_at": f"2026-12-18T1{idx}:00:00+00:00",
            "overall_status": "completed",
            "dataset_filename": "tata_steel.csv",
            "forecast_horizon": 7,
            "pipelines": {"lstm": {"status": "completed"}, "research": {"status": "completed"}, "combined": {"status": "completed"}},
            "reports": {
                "lstm": {
                    "ready": True,
                    "pdf": True,
                    "json": True,
                    "cloudinary": {
                        "pdf": {
                            "public_id": f"stock-intelligence/lstm-reports/{aid}_lstm_pdf",
                            "secure_url": f"https://res.cloudinary.com/test-cloud/raw/upload/stock-intelligence/lstm-reports/{aid}_lstm_pdf",
                            "resource_type": "raw",
                            "format": "pdf",
                            "uploaded_at": "2026-12-18T10:00:00+00:00",
                        },
                        "json": {
                            "public_id": f"stock-intelligence/json-reports/{aid}_lstm_json",
                            "secure_url": f"https://res.cloudinary.com/test-cloud/raw/upload/stock-intelligence/json-reports/{aid}_lstm_json",
                            "resource_type": "raw",
                            "format": "json",
                            "uploaded_at": "2026-12-18T10:00:00+00:00",
                        },
                    },
                }
            },
            "cloudinary_assets": [
                {
                    "analysis_id": aid,
                    "public_id": f"stock-intelligence/lstm-reports/{aid}_lstm_pdf",
                    "resource_type": "raw",
                },
                {
                    "analysis_id": aid,
                    "public_id": f"stock-intelligence/json-reports/{aid}_lstm_json",
                    "resource_type": "raw",
                },
                {
                    "analysis_id": aid,
                    "public_id": f"stock-intelligence/charts/{aid}_actual_vs_predicted",
                    "resource_type": "image",
                },
            ],
        }
        save_analysis_state(adir, state)

    # Local PDF/JSON files are absent; download should retrieve from Cloudinary secure_url.
    def mock_fetch(url, timeout=30):
        if url.endswith("_pdf"):
            return b"%PDF-1.4\n%from-cloudinary\n"
        return b'{"source": "cloudinary"}'

    with patch("routes.analysis_routes.fetch_cloudinary_bytes", side_effect=mock_fetch):
        pdf_resp = test_client.get("/api/reports/20261218T100000_old001/lstm/pdf")
        json_resp = test_client.get("/api/reports/20261218T100000_old001/lstm/json")

    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF-1.4")
    assert json_resp.status_code == 200
    assert json.loads(json_resp.data.decode("utf-8"))["source"] == "cloudinary"

    # Delete completed run -> deletes all associated Cloudinary assets & leaves second run intact.
    destroyed = []

    def mock_destroy(public_id, resource_type="raw", invalidate=True):
        destroyed.append((public_id, resource_type))
        return {"result": "ok"}

    with patch("services.cloudinary_service.cloudinary.uploader.destroy", side_effect=mock_destroy):
        del_resp = test_client.delete("/api/analysis/20261218T100000_old001")

    assert del_resp.status_code == 200
    assert ("stock-intelligence/lstm-reports/20261218T100000_old001_lstm_pdf", "raw") in destroyed
    assert ("stock-intelligence/json-reports/20261218T100000_old001_lstm_json", "raw") in destroyed
    assert ("stock-intelligence/charts/20261218T100000_old001_actual_vs_predicted", "image") in destroyed

    # Second run remains untouched
    list_resp = test_client.get("/api/analysis/list")
    assert [r["analysis_id"] for r in list_resp.get_json()["analyses"]] == ["20261218T110000_new002"]


def test_delete_partial_failure_and_cloudinary_api_failure_handling(client):
    test_client, cfg = client

    aid_partial = "20261218T120000_part01"
    pdir = cfg.REPORTS_FOLDER / "lalitha_jewellery" / f"analysis_{aid_partial}"
    pdir.mkdir(parents=True, exist_ok=True)
    save_analysis_state(
        pdir,
        {
            "analysis_id": aid_partial,
            "company": "lalitha_jewellery",
            "overall_status": "partial_failure",
            "reports": {"lstm": {"ready": True, "pdf": True, "json": False}},
            "cloudinary_assets": [
                {"public_id": f"stock-intelligence/lstm-reports/{aid_partial}_lstm_pdf", "resource_type": "raw"}
            ],
        },
    )

    # Cloudinary returns "not found" -> should still delete local record cleanly
    with patch("services.cloudinary_service.cloudinary.uploader.destroy", return_value={"result": "not found"}):
        resp_ok = test_client.delete(f"/api/analysis/{aid_partial}")
    assert resp_ok.status_code == 200
    assert not pdir.exists()

    # Cloudinary API failure -> returns 502 and preserves local state
    aid_err = "20261218T120500_err001"
    edir = cfg.REPORTS_FOLDER / "lalitha_jewellery" / f"analysis_{aid_err}"
    edir.mkdir(parents=True, exist_ok=True)
    save_analysis_state(
        edir,
        {
            "analysis_id": aid_err,
            "company": "lalitha_jewellery",
            "overall_status": "completed",
            "cloudinary_assets": [
                {"public_id": f"stock-intelligence/lstm-reports/{aid_err}_lstm_pdf", "resource_type": "raw"}
            ],
        },
    )

    with patch("services.cloudinary_service.cloudinary.uploader.destroy", side_effect=RuntimeError("Cloudinary unreachable")):
        resp_err = test_client.delete(f"/api/analysis/{aid_err}")
    assert resp_err.status_code == 502
    assert "Cloud storage cleanup failed" in resp_err.get_json()["error"]
    assert edir.exists()
