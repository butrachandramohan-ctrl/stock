"""Market intelligence synthesis combining verified research with actual Step 2 LSTM outputs."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from schemas.intelligence_schema import validate_intelligence_report
from services.csv_service import read_csv_file
from services.gemini_service import generate_grounded_json
from services.model_storage import load_model_metadata, load_prediction_history, resolve_model_dir
from services.preprocessing_service import compute_dataset_summary
from services.technical_analysis_service import compute_technical_analysis
from utils.file_utils import load_state, resolve_safe_path


def _safe_key(val: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (val or "").strip()).strip("_") or "unknown"


def get_report_cache_filename(
    company_name: str,
    ticker: str,
    dataset_id: str,
    analysis_id: Optional[str] = None,
) -> str:
    """Build a unique report cache filename scoped to company, ticker, dataset_id, and analysis_id."""
    return (
        f"report_{_safe_key(company_name)}_{_safe_key(ticker)}"
        f"_{_safe_key(dataset_id)}_{_safe_key(analysis_id or 'standalone')}.json"
    )


def gather_step2_lstm_context(
    state_file: Path,
    processed_folder: Path,
    models_folder: Path,
    company_name: Optional[str] = None,
    ticker: Optional[str] = None,
) -> dict[str, Any]:
    """Gather actual Step 1 dataset summary and Step 2 LSTM predictions/metrics without altering them."""
    state = load_state(state_file)
    resolved_company = company_name or (state.get("company_name") or state.get("company") if state else None) or "Unknown Company"
    resolved_ticker = ticker or (state.get("ticker") or state.get("symbol") if state else None) or ""
    dataset_id = state.get("dataset_id") if state else None

    model_dir = resolve_model_dir(models_folder, dataset_id, resolved_company, resolved_ticker)
    metadata = load_model_metadata(model_dir)
    pred_history = load_prediction_history(model_dir)

    latest_historical_close = None
    latest_historical_date = None
    dataset_date_range = None

    if state and state.get("processed_filename"):
        try:
            proc_path = resolve_safe_path(processed_folder, state["processed_filename"])
            if proc_path.exists():
                df = read_csv_file(proc_path)
                summary = compute_dataset_summary(df)
                latest_historical_close = summary.get("price_statistics", {}).get("latest_close")
                overview = summary.get("overview", {})
                latest_historical_date = overview.get("end_date")
                dataset_date_range = {
                    "start": overview.get("start_date"),
                    "end": overview.get("end_date"),
                }
        except (ValueError, OSError):
            pass

    # Only include LSTM model/forecast if it belongs to the active dataset_id
    model_matches_dataset = bool(metadata and dataset_id and metadata.get("dataset_id") == dataset_id)
    matching_forecast = next(
        (f for f in pred_history if dataset_id and f.get("dataset_id") == dataset_id),
        None,
    )

    return {
        "company": resolved_company,
        "company_name": resolved_company,
        "ticker": resolved_ticker,
        "dataset_id": dataset_id,
        "has_trained_model": model_matches_dataset,
        "latest_historical_close": latest_historical_close,
        "latest_historical_date": latest_historical_date,
        "dataset_date_range": dataset_date_range,
        "evaluation_metrics": metadata.get("evaluation_metrics") if model_matches_dataset else None,
        "model_config": metadata.get("hyperparameters") if model_matches_dataset else None,
        "lookback_window": metadata.get("lookback_window") if model_matches_dataset else None,
        "latest_forecast": {
            "horizon_trading_days": matching_forecast.get("horizon_trading_days"),
            "generated_at": matching_forecast.get("generated_at"),
            "forecasts": matching_forecast.get("forecasts", []),
        }
        if matching_forecast
        else None,
    }


def _build_analysis_prompt(
    company_name: str,
    ticker: str,
    research: dict[str, Any],
    lstm_ctx: dict[str, Any],
    now_iso: str,
) -> str:
    return f"""You are a senior equity research and quantitative market intelligence analyst.
Synthesize the verified company research below with the actual LSTM model outputs for {company_name} (Ticker: {ticker}).

STRICT INTEGRITY RULES:
1. Analyze ONLY {company_name} ({ticker}). Do NOT reference unrelated companies.
2. NEVER modify, recalculate, or invent any LSTM numerical predictions, dates, or evaluation metrics.
3. NEVER claim that market intelligence or news has been mathematically incorporated into the LSTM predictions.
4. Explain clearly how current company/industry/macro conditions affect the *interpretation* of the LSTM forecast.
5. Do NOT issue guaranteed stock price predictions or unsupported buy/sell recommendations.
6. Clearly cite limitations, unverified sources, and information gaps.

VERIFIED COMPANY & INDUSTRY RESEARCH FOR {company_name} ({ticker}):
{json.dumps({k: v for k, v in research.items() if k != "sources"}, indent=2, default=str)}

ACTUAL STEP 2 LSTM MODEL OUTPUTS FOR {company_name} ({ticker}) (READ-ONLY):
{json.dumps(lstm_ctx, indent=2, default=str)}

Return ONLY a valid JSON object matching this exact schema:
{{
  "company": "{company_name}",
  "company_name": "{company_name}",
  "ticker": "{ticker}",
  "generated_at": "{now_iso}",
  "information_as_of": "{research.get('retrieved_at', now_iso)}",
  "company_overview": {{
    "current_position_summary": "string",
    "business_segments": ["string"],
    "key_developments": "string"
  }},
  "financial_analysis": {{
    "reporting_period": "string",
    "revenue": "string",
    "net_profit_or_loss": "string",
    "ebitda": "string",
    "debt_and_cash_flow": "string",
    "assessment": "string"
  }},
  "company_news": [
    {{
      "headline": "string",
      "published_date": "string",
      "source_name": "string",
      "source_url": "string or null",
      "summary": "string",
      "implication": "positive | negative | neutral"
    }}
  ],
  "steel_industry_analysis": {{
    "indian_market": "string",
    "global_market": "string",
    "policy_and_competition": "string",
    "industry_outlook": "string"
  }},
  "raw_material_analysis": {{
    "iron_ore_and_coking_coal": "string covering key input/operating cost drivers for {company_name}",
    "cost_pressure_assessment": "string"
  }},
  "global_market_analysis": {{
    "macro_and_rates": "string",
    "currency_and_trade": "string"
  }},
  "positive_factors": [
    {{
      "factor": "string",
      "evidence": "string",
      "source_reference": "string"
    }}
  ],
  "negative_factors": [
    {{
      "factor": "string",
      "evidence": "string",
      "source_reference": "string"
    }}
  ],
  "risk_assessment": [
    {{
      "category": "Business Risk | Market Risk | Industry Risk | Model Uncertainty",
      "risk": "string",
      "severity": "High | Medium | Low",
      "supporting_evidence": "string"
    }}
  ],
  "lstm_forecast_context": {{
    "interpretation": "string explaining how market conditions relate to the LSTM forecast without claiming mathematical integration",
    "alignment_or_divergence": "string",
    "key_caveats": ["string"]
  }},
  "overall_outlook": "string",
  "limitations": ["string"],
  "sources": []
}}"""


def load_latest_report(
    intelligence_folder: Path,
    company_name: str,
    ticker: str,
    dataset_id: str,
    analysis_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Load the latest generated market intelligence report matching company, ticker, dataset_id, and analysis_id."""
    report_path = intelligence_folder / get_report_cache_filename(company_name, ticker, dataset_id, analysis_id)
    if not report_path.exists():
        return None
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    if (
        data.get("company_name") != company_name
        or data.get("ticker") != ticker
        or data.get("dataset_id") != dataset_id
        or (analysis_id is not None and data.get("analysis_id") != analysis_id)
    ):
        return None
    return data


def generate_intelligence_report(
    research: dict[str, Any],
    state_file: Path,
    processed_folder: Path,
    models_folder: Path,
    intelligence_folder: Path,
    company_name: str,
    ticker: str,
    dataset_id: str,
    analysis_id: Optional[str] = None,
) -> dict[str, Any]:
    """Generate and validate the combined Market Intelligence Report for the selected company."""
    # Strict company consistency check before synthesis
    if (
        research.get("company_name") != company_name
        or research.get("ticker") != ticker
        or research.get("dataset_id") != dataset_id
        or (analysis_id is not None and research.get("analysis_id") != analysis_id)
    ):
        raise ValueError(
            f"Company context mismatch: research is for '{research.get('company_name')} ({research.get('ticker')})', "
            f"expected '{company_name} ({ticker})'. Please run fresh research."
        )

    lstm_ctx = gather_step2_lstm_context(
        state_file,
        processed_folder,
        models_folder,
        company_name=company_name,
        ticker=ticker,
    )
    now_iso = datetime.now(timezone.utc).isoformat()

    prompt = _build_analysis_prompt(company_name, ticker, research, lstm_ctx, now_iso)
    gemini_res = generate_grounded_json(prompt, use_search_grounding=False)
    report = gemini_res["data"]

    # Enforce immutable metadata, sources, and actual Step 2 LSTM outputs
    report["company"] = company_name
    report["company_name"] = company_name
    report["ticker"] = ticker
    report["dataset_id"] = dataset_id
    if analysis_id:
        report["analysis_id"] = analysis_id
    report["generated_at"] = now_iso
    report["information_as_of"] = research.get("retrieved_at", now_iso)
    report["sources"] = research.get("sources", [])
    report["model_used"] = gemini_res["model_used"]
    report["grounding_used"] = research.get("grounding_used", False)
    if research.get("grounding_fallback_reason"):
        lims = list(report.get("limitations") or [])
        if research["grounding_fallback_reason"] not in lims:
            lims.insert(0, research["grounding_fallback_reason"])
        report["limitations"] = lims
    report["lstm_snapshot"] = lstm_ctx

    # Preserve rich trader fundamental sections & structured financials directly from verified research
    if "structured_financials" in research:
        report["structured_financials"] = research["structured_financials"]
    for sec in (
        "profit_and_loss",
        "balance_sheet_and_debt",
        "cash_flow_analysis",
        "valuation_analysis",
        "competitor_comparison",
        "trader_conclusion",
    ):
        if sec in research and sec not in report:
            report[sec] = research[sec]

    # Attach deterministic technical analysis from the uploaded dataset (read-only)
    tech_analysis = None
    state = load_state(state_file)
    if state and state.get("processed_filename"):
        try:
            proc_path = resolve_safe_path(processed_folder, state["processed_filename"])
            if proc_path.exists():
                tech_analysis = compute_technical_analysis(read_csv_file(proc_path))
        except (ValueError, OSError):
            tech_analysis = None
    report["technical_analysis"] = tech_analysis

    is_valid, errors = validate_intelligence_report(report)
    if not is_valid:
        raise ValueError(f"Generated intelligence report failed validation: {'; '.join(errors)}")

    intelligence_folder.mkdir(parents=True, exist_ok=True)
    report_path = intelligence_folder / get_report_cache_filename(company_name, ticker, dataset_id, analysis_id)
    tmp_path = report_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    tmp_path.replace(report_path)

    return report
