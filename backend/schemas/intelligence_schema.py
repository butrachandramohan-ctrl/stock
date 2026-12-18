"""JSON schema validation for Gemini company research and market intelligence reports."""

from typing import Any

REQUIRED_RESEARCH_KEYS = {
    "company": str,
    "retrieved_at": str,
    "company_overview": dict,
    "financial_information": dict,
    "company_news": list,
    "steel_industry_analysis": dict,
    "raw_material_analysis": dict,
    "global_market_conditions": dict,
}

TRADER_SECTIONS_OPTIONAL = {
    "profit_and_loss": dict,
    "balance_sheet_and_debt": dict,
    "cash_flow_analysis": dict,
    "valuation_analysis": dict,
    "competitor_comparison": list,
    "trader_conclusion": dict,
}

REQUIRED_REPORT_KEYS = {
    "company": str,
    "generated_at": str,
    "information_as_of": str,
    "company_overview": dict,
    "financial_analysis": dict,
    "company_news": list,
    "steel_industry_analysis": dict,
    "raw_material_analysis": dict,
    "global_market_analysis": dict,
    "positive_factors": list,
    "negative_factors": list,
    "risk_assessment": list,
    "lstm_forecast_context": dict,
    "overall_outlook": str,
    "limitations": list,
    "sources": list,
}


def validate_research_payload(data: Any) -> tuple[bool, list[str]]:
    """Validate structured research JSON before caching or returning."""
    if not isinstance(data, dict):
        return False, ["Research payload must be a JSON object."]

    errors: list[str] = []
    for key, expected_type in REQUIRED_RESEARCH_KEYS.items():
        if key not in data:
            errors.append(f"Missing required research field: '{key}'.")
        elif not isinstance(data[key], expected_type):
            errors.append(f"Field '{key}' must be of type {expected_type.__name__}.")

    return len(errors) == 0, errors


def validate_intelligence_report(data: Any) -> tuple[bool, list[str]]:
    """Validate final structured market intelligence report before returning."""
    if not isinstance(data, dict):
        return False, ["Intelligence report must be a JSON object."]

    errors: list[str] = []
    for key, expected_type in REQUIRED_REPORT_KEYS.items():
        if key not in data:
            errors.append(f"Missing required report field: '{key}'.")
        elif not isinstance(data[key], expected_type):
            errors.append(f"Field '{key}' must be of type {expected_type.__name__}.")

    if "overall_outlook" in data and isinstance(data["overall_outlook"], str) and not data["overall_outlook"].strip():
        errors.append("Field 'overall_outlook' must not be empty.")

    return len(errors) == 0, errors
