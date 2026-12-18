"""End-to-end tests for automated concurrent analysis, retry, and PDF/JSON report downloads."""

import io
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config
from services.gemini_service import GeminiServiceError


@pytest.fixture()
def client(tmp_path):
    class TestConfig(Config):
        TESTING = True
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODELS_FOLDER = tmp_path / "models"
        INTELLIGENCE_FOLDER = tmp_path / "intelligence"
        REPORTS_FOLDER = tmp_path / "reports"
        STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    app = create_app(TestConfig)
    with app.test_client() as test_client:
        yield test_client, TestConfig


def _build_ohlcv_csv(num_rows: int = 120) -> bytes:
    dates = pd.bdate_range("2024-01-01", periods=num_rows)
    rows = ["Date,Open,High,Low,Close,Volume"]
    price = 120.0
    for i, d in enumerate(dates):
        delta = np.sin(i / 5.0) * 1.5 + 0.25
        open_p = round(price, 2)
        close_p = round(max(10.0, open_p + delta), 2)
        high_p = round(max(open_p, close_p) + 1.2, 2)
        low_p = round(max(1.0, min(open_p, close_p) - 1.1), 2)
        vol = 1000000 + (i * 5000)
        rows.append(f"{d.strftime('%Y-%m-%d')},{open_p},{high_p},{low_p},{close_p},{vol}")
        price = close_p
    return ("\n".join(rows) + "\n").encode("utf-8")


MOCK_RESEARCH = {
    "data": {
        "company": "Tata Steel",
        "retrieved_at": "2026-12-15T06:00:00+00:00",
        "company_overview": {"summary": "Integrated steel producer.", "business_segments": ["India", "Europe"], "major_developments": "Kalinganagar expansion."},
        "financial_information": {"reporting_period": "Q2 FY26", "revenue": "INR 53,905 Cr", "net_profit_or_loss": "Not found in available sources", "ebitda": "Not found in available sources", "debt_position": "Stable", "cash_flow": "Positive", "summary": "Steady quarter."},
        "company_news": [{"headline": "Capacity expansion", "published_date": "2026-12-01", "source_name": "Tata Steel", "source_url": "https://www.tatasteel.com/news", "summary": "Update."}],
        "steel_industry_analysis": {"indian_market_conditions": "Strong domestic demand.", "global_demand_supply": "Balanced."},
        "raw_material_analysis": {"iron_ore_trends": "Stable", "coking_coal_trends": "Volatile", "availability_and_cost_impact": "Moderate pressure."},
        "global_market_conditions": {"macroeconomic_outlook": "Mixed"},
        "cited_sources": [],
    },
    "grounding_used": True,
    "grounding_sources": [{"title": "Tata Steel", "url": "https://www.tatasteel.com/news"}],
    "search_queries": ["Tata Steel"],
    "model_used": "gemini-3.5-flash-lite",
}

MOCK_COMBINED = {
    "data": {
        "company": "Tata Steel",
        "generated_at": "2026-12-15T06:01:00+00:00",
        "information_as_of": "2026-12-15T06:00:00+00:00",
        "company_overview": {"current_position_summary": "Leading Indian steelmaker."},
        "financial_analysis": {"reporting_period": "Q2 FY26", "revenue": "INR 53,905 Cr", "net_profit_or_loss": "Not found in available sources", "ebitda": "Not found in available sources"},
        "company_news": MOCK_RESEARCH["data"]["company_news"],
        "steel_industry_analysis": {"industry_outlook": "Positive domestic outlook."},
        "raw_material_analysis": {"cost_pressure_assessment": "Coking coal remains key watchpoint."},
        "global_market_analysis": {"macro_and_rates": "Mixed."},
        "positive_factors": [{"factor": "Domestic demand", "evidence": "Infrastructure push", "source_reference": "Tata Steel"}],
        "negative_factors": [{"factor": "Coal volatility", "evidence": "Import prices", "source_reference": "Market"}],
        "risk_assessment": [{"category": "Industry Risk", "risk": "Global imports", "severity": "Medium", "supporting_evidence": "Trade data"}],
        "lstm_forecast_context": {"interpretation": "Qualitative context only.", "alignment_or_divergence": "Aligned", "key_caveats": ["Uncertainty grows over horizon."]},
        "overall_outlook": "Balanced outlook supported by Indian demand.",
        "limitations": ["Recursive forecast uncertainty."],
        "sources": [],
    },
    "grounding_used": False,
    "grounding_sources": [],
    "search_queries": [],
    "model_used": "gemini-3.5-flash-lite",
}


def test_automated_analysis_full_pipeline_and_downloads(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    up = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(_build_ohlcv_csv(120)), "tatasteel.csv")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    dataset_id = up.get_json()["dataset_id"]

    # Must block analysis before Company Information form is submitted
    blocked = test_client.post("/api/analysis/start", json={"forecast_horizon": 7})
    assert blocked.status_code == 400
    assert "Company profile is required" in blocked.get_json()["error"]

    # Save & update company profile (Test A: Tata Steel Limited)
    prof_res = test_client.post(
        "/api/company/profile",
        json={
            "dataset_id": dataset_id,
            "company_name": "Tata Steel Limited",
            "ticker": "TATASTEEL",
            "exchange": "NSE",
            "industry": "Steel and Metals",
            "company_description": "Integrated steel manufacturer.",
            "website": "https://www.tatasteel.com/",
        },
    )
    assert prof_res.status_code == 200
    assert test_client.get(f"/api/company/profile/{dataset_id}").status_code == 200

    with patch("services.company_research_service.generate_grounded_json", return_value=MOCK_RESEARCH), patch(
        "services.intelligence_analysis_service.generate_grounded_json", return_value=MOCK_COMBINED
    ):
        start_res = test_client.post(
            "/api/analysis/start",
            json={
                "company": "Tata Steel Limited",
                "ticker": "TATASTEEL",
                "forecast_horizon": 7,
                "model_config": {"lookback_window": 15, "epochs": 2, "batch_size": 16},
                "force_refresh_research": True,
            },
        )
        assert start_res.status_code == 202
        analysis_id = start_res.get_json()["analysis_id"]

        deadline = time.time() + 120
        st = None
        while time.time() < deadline:
            st = test_client.get(f"/api/analysis/status/{analysis_id}").get_json()
            if st["overall_status"] != "running":
                break
            time.sleep(0.5)

        assert st is not None
        assert st["overall_status"] == "completed", st
        assert st["pipelines"]["lstm"]["progress_percent"] == 100
        assert st["pipelines"]["research"]["progress_percent"] == 100
        assert st["pipelines"]["combined"]["progress_percent"] == 100

    # Verify manifest and all 6 downloadable files
    manifest = test_client.get(f"/api/reports/{analysis_id}").get_json()
    for rtype in ("lstm", "research", "combined"):
        assert manifest["reports"][rtype]["ready"] is True
        pdf_res = test_client.get(f"/api/reports/{analysis_id}/{rtype}/pdf")
        assert pdf_res.status_code == 200
        assert pdf_res.data.startswith(b"%PDF")

        json_res = test_client.get(f"/api/reports/{analysis_id}/{rtype}/json")
        assert json_res.status_code == 200
        assert json_res.get_json()["company"] == "Tata Steel Limited"

    # Verify list endpoint preserves runs
    runs = test_client.get("/api/analysis/list").get_json()["analyses"]
    assert any(r["analysis_id"] == analysis_id for r in runs)


def test_partial_failure_preserves_lstm_and_allows_retry(client, monkeypatch):
    test_client, _ = client
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    up = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(_build_ohlcv_csv(120)), "tatasteel.csv")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    dataset_id = up.get_json()["dataset_id"]

    assert test_client.post(
        "/api/company/profile",
        json={
            "dataset_id": dataset_id,
            "company_name": "Tata Steel Limited",
            "ticker": "TATASTEEL",
            "industry": "Steel and Metals",
            "company_description": "Integrated steel manufacturer.",
        },
    ).status_code == 200

    with patch(
        "services.company_research_service.generate_grounded_json",
        side_effect=GeminiServiceError("Quota exceeded", 429),
    ):
        start_res = test_client.post(
            "/api/analysis/start",
            json={
                "forecast_horizon": 7,
                "model_config": {"lookback_window": 15, "epochs": 2, "batch_size": 16},
                "force_refresh_research": True,
            },
        )
        analysis_id = start_res.get_json()["analysis_id"]

        deadline = time.time() + 120
        st = None
        while time.time() < deadline:
            st = test_client.get(f"/api/analysis/status/{analysis_id}").get_json()
            if st["overall_status"] != "running":
                break
            time.sleep(0.5)

        assert st["overall_status"] == "partial_failure"
        assert st["pipelines"]["lstm"]["status"] == "completed"
        assert st["pipelines"]["research"]["status"] == "failed"
        assert test_client.get(f"/api/reports/{analysis_id}/lstm/pdf").status_code == 200

    # Retry only failed pipeline (research)
    with patch("services.company_research_service.generate_grounded_json", return_value=MOCK_RESEARCH), patch(
        "services.intelligence_analysis_service.generate_grounded_json", return_value=MOCK_COMBINED
    ):
        retry_res = test_client.post(f"/api/analysis/retry/{analysis_id}", json={"pipeline": "failed"})
        assert retry_res.status_code == 202

        deadline = time.time() + 30
        while time.time() < deadline:
            st = test_client.get(f"/api/analysis/status/{analysis_id}").get_json()
            if st["overall_status"] != "running":
                break
            time.sleep(0.3)

        assert st["overall_status"] == "completed", st
        assert test_client.get(f"/api/reports/{analysis_id}/combined/pdf").status_code == 200


def test_scenario_b_reliance_industries_dynamic_context_and_isolation(client, monkeypatch):
    """Test B: Upload Reliance Industries Limited dataset + profile and verify zero Tata Steel leakage."""
    test_client, _ = client
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    up = test_client.post(
        "/api/upload",
        data={"file": (io.BytesIO(_build_ohlcv_csv(120)), "reliance.csv")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    up_json = up.get_json()
    dataset_id = up_json["dataset_id"]
    assert up_json["has_company_profile"] is False

    prof_res = test_client.post(
        "/api/company/profile",
        json={
            "dataset_id": dataset_id,
            "company_name": "Reliance Industries Limited",
            "ticker": "RELIANCE",
            "exchange": "NSE",
            "industry": "Energy, Retail, Telecommunications and Conglomerate",
            "company_description": "Indian multinational conglomerate across energy, retail, and telecom.",
            "website": "https://www.ril.com/",
        },
    )
    assert prof_res.status_code == 200
    assert prof_res.get_json()["profile"]["company_name"] == "Reliance Industries Limited"

    captured_prompts = []

    def _fake_gemini(prompt, use_search_grounding=True):
        captured_prompts.append(prompt)
        if use_search_grounding:
            return {
                "data": {
                    "company": "Reliance Industries",
                    "retrieved_at": "2026-12-15T06:00:00+00:00",
                    "company_overview": {"summary": "Conglomerate across energy, retail, and telecom."},
                    "financial_information": {"reporting_period": "Q2 FY26", "revenue": "INR 2,35,000 Cr"},
                    "company_news": [{"headline": "Jio expansion", "published_date": "2026-12-01", "source_name": "RIL", "source_url": "https://www.ril.com", "summary": "Update."}],
                    "steel_industry_analysis": {"indian_market_conditions": "Strong digital & retail demand."},
                    "raw_material_analysis": {"iron_ore_trends": "Crude refining margins stable.", "coking_coal_trends": "Telecom ARPU rising."},
                    "global_market_conditions": {"macroeconomic_outlook": "Mixed."},
                    "cited_sources": [],
                },
                "grounding_used": False,
                "grounding_sources": [],
                "search_queries": [],
                "model_used": "gemini-3.5-flash-lite",
            }
        return {
            "data": {
                "company": "Reliance Industries",
                "generated_at": "2026-12-15T06:01:00+00:00",
                "information_as_of": "2026-12-15T06:00:00+00:00",
                "company_overview": {"current_position_summary": "India's largest private-sector conglomerate."},
                "financial_analysis": {"reporting_period": "Q2 FY26", "revenue": "INR 2,35,000 Cr"},
                "company_news": [],
                "steel_industry_analysis": {"industry_outlook": "Positive telecom & retail outlook."},
                "raw_material_analysis": {"cost_pressure_assessment": "Refining & crude feedstock spreads."},
                "global_market_analysis": {"macro_and_rates": "Stable."},
                "positive_factors": [{"factor": "Retail & Jio growth", "evidence": "Subscriber growth", "source_reference": "RIL"}],
                "negative_factors": [{"factor": "Crude volatility", "evidence": "O2C margins", "source_reference": "Market"}],
                "risk_assessment": [{"category": "Market Risk", "risk": "Commodity swings", "severity": "Medium", "supporting_evidence": "O2C"}],
                "lstm_forecast_context": {"interpretation": "Qualitative context for Reliance Industries.", "alignment_or_divergence": "Aligned", "key_caveats": ["Uncertainty."]},
                "overall_outlook": "Constructive outlook for Reliance Industries.",
                "limitations": [],
                "sources": [],
            },
            "grounding_used": False,
            "grounding_sources": [],
            "search_queries": [],
            "model_used": "gemini-3.5-flash-lite",
        }

    with patch("services.company_research_service.generate_grounded_json", side_effect=_fake_gemini), patch(
        "services.intelligence_analysis_service.generate_grounded_json", side_effect=_fake_gemini
    ):
        start_res = test_client.post(
            "/api/analysis/start",
            json={
                "company": "Reliance Industries Limited",
                "ticker": "RELIANCE",
                "forecast_horizon": 7,
                "model_config": {"lookback_window": 15, "epochs": 2, "batch_size": 16},
            },
        )
        assert start_res.status_code == 202
        analysis_id = start_res.get_json()["analysis_id"]

        deadline = time.time() + 120
        st = None
        while time.time() < deadline:
            st = test_client.get(f"/api/analysis/status/{analysis_id}").get_json()
            if st["overall_status"] != "running":
                break
            time.sleep(0.5)

        assert st["overall_status"] == "completed", st

    # Verify prompts never mentioned Tata Steel and did mention Reliance Industries Limited (RELIANCE)
    assert len(captured_prompts) == 2
    for p in captured_prompts:
        assert "Reliance Industries Limited" in p
        assert "RELIANCE" in p
        assert "https://www.ril.com/" in p
        assert "Tata Steel" not in p

    # Verify all 3 JSON reports & PDFs belong to Reliance Industries Limited
    for rtype in ("lstm", "research", "combined"):
        j = test_client.get(f"/api/reports/{analysis_id}/{rtype}/json").get_json()
        assert j["company"] == "Reliance Industries Limited"
        assert j["ticker"] == "RELIANCE"
        pdf = test_client.get(f"/api/reports/{analysis_id}/{rtype}/pdf")
        assert pdf.status_code == 200
        assert pdf.data.startswith(b"%PDF")

