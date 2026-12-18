"""Tests for Step 3 Gemini Market Intelligence routes, schema validation, and source verification."""

import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config
from schemas.intelligence_schema import validate_intelligence_report, validate_research_payload
from services.source_validation_service import validate_and_enrich_sources


@pytest.fixture()
def client(tmp_path):
    class TestConfig(Config):
        TESTING = True
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODELS_FOLDER = tmp_path / "models"
        INTELLIGENCE_FOLDER = tmp_path / "intelligence"
        STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    app = create_app(TestConfig)
    with app.test_client() as test_client:
        yield test_client, TestConfig


def test_intelligence_status_never_exposes_api_key(client, monkeypatch):
    test_client, _ = client
    secret = "AIzaSyTestSecretKeyValue123456"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    res = test_client.get("/api/intelligence/status")
    assert res.status_code == 200
    raw_body = res.get_data(as_text=True)
    assert secret not in raw_body
    data = res.get_json()
    assert data["gemini"]["configured"] is True
    assert data["gemini"]["model"] == "gemini-2.5-flash"


def test_schema_validation_rejects_incomplete_payload():
    ok_res, errs_res = validate_research_payload({"company": "Tata Steel"})
    assert ok_res is False
    assert len(errs_res) > 0

    ok_rep, errs_rep = validate_intelligence_report({"company": "Tata Steel", "overall_outlook": ""})
    assert ok_rep is False
    assert len(errs_rep) > 0


def test_source_validation_flags_unverified_and_stale_urls():
    cited = [
        {"source_name": "Tata Steel IR", "url": "https://www.tatasteel.com/investors/", "published_date": "2020-01-15"},
        {"source_name": "Unverified Blog", "url": "https://fake-ungrounded.example/post", "published_date": "2026-12-01"},
    ]
    grounding = [{"title": "Tata Steel Investors", "url": "https://www.tatasteel.com/investors/"}]

    enriched = validate_and_enrich_sources(cited, grounding)
    by_name = {item["source_name"]: item for item in enriched}

    assert by_name["Tata Steel IR"]["verified"] is True
    assert by_name["Tata Steel IR"]["is_stale"] is True
    assert by_name["Unverified Blog"]["verified"] is False


def test_research_and_analysis_workflow_with_mocked_gemini(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-present")

    mock_research_json = {
        "data": {
            "company": "Tata Steel",
            "retrieved_at": "2026-12-15T06:00:00+00:00",
            "company_overview": {"summary": "Integrated steel producer."},
            "financial_information": {"reporting_period": "Q2 FY26", "revenue": "Not found in available sources"},
            "company_news": [
                {
                    "headline": "Tata Steel expansion update",
                    "published_date": "2026-12-01",
                    "source_name": "Tata Steel",
                    "source_url": "https://www.tatasteel.com/news",
                    "summary": "Capacity update.",
                }
            ],
            "steel_industry_analysis": {"indian_market": "Steady domestic demand."},
            "raw_material_analysis": {"iron_ore_trends": "Stable."},
            "global_market_conditions": {"macroeconomic_outlook": "Mixed."},
            "cited_sources": [],
        },
        "grounding_used": True,
        "grounding_sources": [{"title": "Tata Steel", "url": "https://www.tatasteel.com/news"}],
        "search_queries": ["Tata Steel latest news"],
        "model_used": "gemini-2.5-flash",
    }

    mock_report_json = {
        "data": {
            "company": "Tata Steel",
            "generated_at": "2026-12-15T06:01:00+00:00",
            "information_as_of": "2026-12-15T06:00:00+00:00",
            "company_overview": {"current_position_summary": "Leading Indian steelmaker."},
            "financial_analysis": {"reporting_period": "Q2 FY26", "revenue": "Not found in available sources"},
            "company_news": mock_research_json["data"]["company_news"],
            "steel_industry_analysis": {"indian_market": "Steady domestic demand."},
            "raw_material_analysis": {"iron_ore_and_coking_coal": "Coking coal volatility remains a watchpoint."},
            "global_market_analysis": {"macro_and_rates": "Global rates elevated."},
            "positive_factors": [{"factor": "Domestic demand", "evidence": "Infrastructure spend", "source_reference": "Tata Steel"}],
            "negative_factors": [{"factor": "Input cost", "evidence": "Coal prices", "source_reference": "Market"}],
            "risk_assessment": [{"category": "Industry Risk", "risk": "Global oversupply", "severity": "Medium", "supporting_evidence": "Trade data"}],
            "lstm_forecast_context": {
                "interpretation": "Qualitative context only; not mathematically incorporated into LSTM.",
                "alignment_or_divergence": "Consistent with neutral trend.",
                "key_caveats": ["Recursive uncertainty accumulates over horizon."],
            },
            "overall_outlook": "Balanced outlook supported by Indian demand with input-cost risks.",
            "limitations": ["No live LSTM forecast generated in this unit test."],
            "sources": [],
        },
        "grounding_used": False,
        "grounding_sources": [],
        "search_queries": [],
        "model_used": "gemini-2.5-flash",
    }

    with patch("services.company_research_service.generate_grounded_json", return_value=mock_research_json), patch(
        "services.intelligence_analysis_service.generate_grounded_json", return_value=mock_report_json
    ):
        res = test_client.post(
            "/api/intelligence/analyze",
            json={
                "company_name": "Tata Steel",
                "ticker": "TATASTEEL",
                "dataset_id": "ds_test_1",
                "force_refresh": True,
            },
        )
        assert res.status_code == 202

        deadline = time.time() + 10
        while time.time() < deadline:
            st = test_client.get("/api/intelligence/status").get_json()
            if st["job"]["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)

        assert st["job"]["status"] == "completed", st["job"].get("error")

        rep_res = test_client.get("/api/intelligence/report?company=Tata%20Steel&ticker=TATASTEEL&dataset_id=ds_test_1")
        assert rep_res.status_code == 200
        rep = rep_res.get_json()
        assert rep["company"] == "Tata Steel"
        assert rep["ticker"] == "TATASTEEL"
        assert "lstm_snapshot" in rep
        assert rep["sources"][0]["verified"] is True
