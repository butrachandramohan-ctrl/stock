"""Tests for the Calibrated Hybrid LSTM + Gemini Prediction Engine, 4-tab UI branding, and 3-company isolation."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import Config
from services.hybrid_prediction_service import extract_structured_signals, run_hybrid_prediction
from services.pdf_report_service import generate_combined_report_files


def _sample_verified_research(company_name: str, ticker: str, source_url: str) -> dict:
    return {
        "company": company_name,
        "company_name": company_name,
        "ticker": ticker,
        "retrieved_at": "2026-12-16T06:00:00Z",
        "structured_financials": {
            "profit_and_loss": {
                "revenue": {"value": 7019.61, "unit": "INR crore", "period": "Q2 FY2027", "verification_status": "verified_primary"},
                "net_profit": {"value": 252.90, "unit": "INR crore", "period": "Q2 FY2027", "verification_status": "verified_primary"},
                "operating_margin": {"value": 6.28, "unit": "%", "period": "Q2 FY2027", "verification_status": "calculated"},
            },
            "balance_sheet": {"total_debt": {"value": 1200.0, "unit": "INR crore", "period": "FY2026", "verification_status": "verified_secondary"}},
            "cash_flow": {"operating_cash_flow": {"value": 310.0, "unit": "INR crore", "period": "FY2026", "verification_status": "verified_secondary"}},
            "valuation": {"pe_ratio": {"value": 24.5, "unit": "x", "period": "Current", "verification_status": "verified_secondary"}},
        },
        "company_news": [
            {"headline": f"{company_name} quarterly performance update", "implication": "positive"},
            {"headline": f"{company_name} capacity expansion", "implication": "positive"},
        ],
        "steel_industry_analysis": {"industry_outlook": f"Steady demand backdrop for {company_name}."},
        "positive_factors": [{"factor": "Revenue growth", "evidence": "Verified quarterly growth"}],
        "negative_factors": [{"factor": "Input cost volatility", "evidence": "Commodity price swings"}],
        "risk_assessment": [{"category": "Market Risk", "severity": "Medium", "risk": "Macro volatility", "supporting_evidence": "Verified"}],
        "sources": [
            {
                "source_name": "Official Exchange Filing",
                "url": source_url,
                "published_date": "2026-11-15",
                "verification_status": "verified_primary",
            }
        ],
    }


def _sample_test_predictions(n: int = 25) -> dict:
    base = 100.0 + np.cumsum(np.sin(np.arange(n) / 3.0) * 1.2 + 0.3)
    preds = base + np.cos(np.arange(n) / 2.0) * 0.8
    return {
        "dates": [f"2026-11-{i + 1:02d}" for i in range(n)],
        "actual_prices": [round(float(x), 2) for x in base],
        "predicted_prices": [round(float(x), 2) for x in preds],
    }


def _sample_lstm_forecast(horizon: int = 7, start_price: float = 125.0) -> dict:
    return {
        "latest_historical_close": start_price,
        "horizon_trading_days": horizon,
        "forecasts": [
            {
                "trading_day": d,
                "date": f"T+{d}",
                "predicted_price": round(start_price + d * 0.6, 2),
                "lower_95": round(start_price + d * 0.6 - 2.5, 2),
                "upper_95": round(start_price + d * 0.6 + 2.5, 2),
            }
            for d in range(1, horizon + 1)
        ],
    }


def test_structured_signals_rejects_unverified_claims():
    unverified_research = {
        "company_name": "Unknown Co",
        "ticker": "UNKNOWN",
        "sources": [{"source_name": "Unverified Blog", "url": None, "verification_status": "unverified"}],
    }
    bundle = extract_structured_signals("Unknown Co", "UNKNOWN", unverified_research, use_gemini=False)
    assert bundle["verified_signal_count"] == 0
    for sig in bundle["signals"].values():
        assert sig["score"] is None
        assert sig["verified"] is False


def test_hybrid_calibrated_vs_experimental_modes():
    research = _sample_verified_research("Tata Steel Limited", "TATASTEEL", "https://www.nseindia.com/tatasteel")
    lstm_fc = _sample_lstm_forecast(horizon=7, start_price=150.0)

    # Calibrated mode: >= 15 test predictions + >= 3 verified signals
    cal = run_hybrid_prediction(
        company_name="Tata Steel Limited",
        ticker="TATASTEEL",
        test_predictions=_sample_test_predictions(25),
        lstm_forecast=lstm_fc,
        research=research,
        use_gemini_scoring=False,
    )
    assert cal["hybrid_status"] == "calibrated"
    assert cal["is_calibrated"] is True
    assert cal["walk_forward_validation"] is not None
    assert cal["walk_forward_validation"]["walk_forward_samples"] >= 5
    assert len(cal["forecasts"]) == 7
    for row in cal["forecasts"]:
        assert {"lstm_predicted_price", "hybrid_predicted_price", "difference", "expected_pct_change", "lower_95", "upper_95"} <= set(row.keys())

    # Experimental mode: insufficient test history (< 15 rows)
    exp = run_hybrid_prediction(
        company_name="Tata Steel Limited",
        ticker="TATASTEEL",
        test_predictions=_sample_test_predictions(8),
        lstm_forecast=lstm_fc,
        research=research,
        use_gemini_scoring=False,
    )
    assert exp["hybrid_status"] == "experimental"
    assert exp["is_calibrated"] is False
    assert exp["walk_forward_validation"] is None


@pytest.mark.parametrize(
    "company_name,ticker,exchange,industry,url",
    [
        ("Reliance Industries Limited", "RELIANCE", "NSE", "Energy and Conglomerate", "https://www.ril.com/investors"),
        ("Lalithaa Jewellery Mart Limited", "LALITHAA", "NSE", "Jewellery Retail", "https://www.nseindia.com/lalithaa"),
        ("Tata Steel Limited", "TATASTEEL", "NSE", "Steel and Metals", "https://www.tatasteel.com/investors"),
    ],
)
def test_multi_company_hybrid_and_combined_reports(tmp_path, company_name, ticker, exchange, industry, url):
    research = _sample_verified_research(company_name, ticker, url)
    hybrid = run_hybrid_prediction(
        company_name=company_name,
        ticker=ticker,
        test_predictions=_sample_test_predictions(24),
        lstm_forecast=_sample_lstm_forecast(7, 250.0),
        research=research,
        use_gemini_scoring=False,
    )
    assert hybrid["company_name"] == company_name
    assert hybrid["ticker"] == ticker
    assert hybrid["hybrid_status"] == "calibrated"

    out_dir = tmp_path / ticker
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "analysis_id": f"test_{ticker}",
        "company": company_name,
        "company_name": company_name,
        "ticker": ticker,
        "exchange": exchange,
        "industry": industry,
        "generated_at": "2026-12-16T06:00:00Z",
        "overall_outlook": f"Balanced outlook for {company_name} ({ticker}).",
        "lstm_snapshot": {
            "latest_historical_close": 250.0,
            "evaluation_metrics": {"mae": 1.8, "rmse": 2.3, "mape": 0.9, "r2": 0.88},
            "latest_forecast": _sample_lstm_forecast(7, 250.0),
        },
        "structured_signals": hybrid["structured_signals"],
        "hybrid_prediction": hybrid,
        "financial_analysis": {"reporting_period": "Q2 FY2027", "revenue": "7019.61 Cr", "net_profit_or_loss": "252.90 Cr", "ebitda": "440.84 Cr"},
        "steel_industry_analysis": {"industry_outlook": "Stable"},
        "raw_material_analysis": {"cost_pressure_assessment": "Moderate"},
        "positive_factors": research["positive_factors"],
        "negative_factors": research["negative_factors"],
        "risk_assessment": research["risk_assessment"],
        "lstm_forecast_context": {"interpretation": "Aligned with fundamentals.", "alignment_or_divergence": "Aligned"},
        "limitations": ["Market risks apply."],
        "sources": research["sources"],
    }
    pdf_path, json_path = generate_combined_report_files(out_dir, payload)
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000
    assert json_path.exists()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["company_name"] == company_name
    assert saved["hybrid_prediction"]["hybrid_status"] == "calibrated"


def test_cleaned_dataset_download_endpoint(tmp_path):
    class TestConfig(Config):
        TESTING = True
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODELS_FOLDER = tmp_path / "models"
        STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    app = create_app(TestConfig)
    with app.test_client() as client:
        csv_bytes = b"Date,Open,High,Low,Close,Volume\n2026-01-01,100,105,99,103,10000\n2026-01-02,103,107,101,106,12000\n"
        assert client.post("/api/upload", data={"file": (io.BytesIO(csv_bytes), "reliance.csv")}, content_type="multipart/form-data").status_code == 201
        assert client.post("/api/dataset/preprocess", json={"missing_method": "ffill"}).status_code == 200
        dl = client.get("/api/dataset/download")
        assert dl.status_code == 200
        assert "text/csv" in dl.content_type
        assert b"Date,Open,High,Low,Close,Volume" in dl.data


def test_final_branding_and_four_tab_navigation():
    pages = ["index.html", "upload.html", "dataset.html", "analysis.html"]
    for name in pages:
        html = (FRONTEND_DIR / name).read_text(encoding="utf-8")
        assert "AI-Powered Stock Price Prediction and Market Intelligence System" in html
        assert "Tata Steel Intelligence" not in html
        nav_block = html.split("<nav")[1].split("</nav>")[0]
        assert "predictions.html" not in nav_block
        assert "intelligence.html" not in nav_block
        assert nav_block.count('class="nav-item"') == 4
    assert (FRONTEND_DIR / "img" / "dashboard-bg.jpg").exists()


def test_delete_analysis_run_endpoint(tmp_path):
    class TestConfig(Config):
        TESTING = True
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        MODELS_FOLDER = tmp_path / "models"
        REPORTS_FOLDER = tmp_path / "reports"
        STATE_FILE = PROCESSED_FOLDER / ".dataset_state.json"

    run_dir = TestConfig.REPORTS_FOLDER / "Tata_Steel" / "analysis_del123"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "analysis_state.json").write_text(json.dumps({"analysis_id": "del123"}), encoding="utf-8")

    app = create_app(TestConfig)
    with app.test_client() as client:
        res = client.delete("/api/analysis/del123")
        assert res.status_code == 200
        assert not run_dir.exists()
        assert client.delete("/api/analysis/del123").status_code == 404
