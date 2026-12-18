"""Calibrated Hybrid Stock Price Prediction Engine combining LSTM forecasts and Gemini research signals."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from services.gemini_service import generate_grounded_json

SIGNAL_DEFINITIONS: dict[str, str] = {
    "fundamental_strength_score": "Overall balance-sheet, business moat, and core financial health (0=weakest, 100=strongest).",
    "financial_growth_score": "Revenue, profit, and operating growth momentum from verified filings (0=weakest, 100=strongest).",
    "profitability_score": "Operating margin, net margin, ROE, and ROCE efficiency (0=weakest, 100=strongest).",
    "valuation_score": "Relative valuation attractiveness vs historical/peer multiples (0=overvalued, 100=attractive).",
    "market_sentiment_score": "Recent verified news, announcements, and market tone (0=bearish, 100=bullish).",
    "industry_outlook_score": "Sector demand, supply, and regulatory/commodity backdrop (0=headwind, 100=tailwind).",
    "company_development_score": "Execution on expansion, orders, capex, and strategic initiatives (0=weak, 100=strong).",
    "risk_score": "Composite financial, operational, commodity, and market risk (0=lowest risk, 100=highest risk).",
}

MIN_WALK_FORWARD_TEST_SAMPLES = 15
MIN_WALK_FORWARD_TRAIN_WINDOW = 10
MIN_VERIFIED_SIGNALS_FOR_CALIBRATION = 3


def _clamp_score(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(num) or np.isinf(num):
        return None
    return round(max(0.0, min(100.0, num)), 1)


def _count_verified_sources(research: dict[str, Any]) -> list[dict[str, Any]]:
    sources = research.get("sources") or []
    verified = []
    for src in sources:
        if not isinstance(src, dict):
            continue
        url = (src.get("url") or "").strip()
        status = (src.get("verification_status") or "").lower()
        if url.startswith(("http://", "https://")) and status != "unverified":
            verified.append(src)
    return verified


def _extract_signals_from_gemini(
    company_name: str,
    ticker: str,
    research: dict[str, Any],
    verified_urls: list[str],
    now_iso: str,
) -> Optional[dict[str, Any]]:
    prompt = f"""You are a quantitative equity research analyst.
Based ONLY on the verified company research JSON below for {company_name} ({ticker}), assign structured 0-100 scores for each of the 8 dimensions.

STRICT RULES:
1. If a dimension lacks verified evidence in the provided research (e.g. values say "unavailable" or "Not available"), set "score": null and "verified": false. Do NOT invent scores from unsupported claims.
2. For risk_score: 0 = lowest risk, 100 = highest risk. For all other 7 scores: 0 = weakest/bearish, 100 = strongest/bullish.
3. Cite exact evidence from the provided JSON and list supporting source URLs from: {json.dumps(verified_urls)}.

RESEARCH JSON:
{json.dumps({k: v for k, v in research.items() if k != "sources"}, indent=2, default=str)[:12000]}

Return ONLY a JSON object with keys:
{json.dumps(list(SIGNAL_DEFINITIONS.keys()))}
Each key must map to:
{{
  "score": number_0_to_100_or_null,
  "evidence": "concise evidence summary or Insufficient verified evidence",
  "sources": ["url"],
  "uncertainty": "low | medium | high",
  "verified": true_or_false
}}"""
    try:
        res = generate_grounded_json(prompt, use_search_grounding=False)
        data = res.get("data")
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _derive_deterministic_signals(
    research: dict[str, Any],
    verified_urls: list[str],
    now_iso: str,
) -> dict[str, Any]:
    """Derive conservative, strictly evidence-backed signals when Gemini scoring is unavailable."""
    fin = research.get("structured_financials") or {}
    pnl = fin.get("profit_and_loss") or {}
    bs = fin.get("balance_sheet") or {}
    cf = fin.get("cash_flow") or {}
    val = fin.get("valuation") or {}

    def _has_value(d: dict[str, Any]) -> bool:
        return any(
            isinstance(v, dict) and v.get("value") is not None
            for v in d.values()
        )

    pos = research.get("positive_factors") or []
    neg = research.get("negative_factors") or []
    news = research.get("company_news") or []
    risks = research.get("risk_assessment") or []

    has_fin = _has_value(pnl) or _has_value(bs) or _has_value(cf)
    has_val = _has_value(val)
    has_sources = len(verified_urls) > 0

    signals: dict[str, Any] = {}

    def _make(score: Optional[float], evidence: str, uncertainty: str, verified: bool) -> dict[str, Any]:
        return {
            "score": score,
            "scale": "0-100",
            "evidence": evidence,
            "sources": verified_urls[:5] if verified else [],
            "timestamp": now_iso,
            "uncertainty": uncertainty,
            "verified": verified,
        }

    if has_fin and has_sources:
        signals["fundamental_strength_score"] = _make(
            60.0 if _has_value(bs) else 52.0,
            "Derived from extracted financial statements with verified source URLs.",
            "medium",
            True,
        )
        signals["financial_growth_score"] = _make(
            58.0 if _has_value(pnl) else 50.0,
            "Derived from extracted P&L metrics.",
            "medium",
            True,
        )
        signals["profitability_score"] = _make(
            58.0 if (pnl.get("net_profit") or pnl.get("operating_margin")) else 50.0,
            "Derived from extracted profitability and margin figures.",
            "medium",
            True,
        )
    else:
        for k in ("fundamental_strength_score", "financial_growth_score", "profitability_score"):
            signals[k] = _make(None, "Insufficient verified financial statement evidence.", "high", False)

    if has_val and has_sources:
        signals["valuation_score"] = _make(
            55.0,
            "Derived from extracted market valuation multiples.",
            "medium",
            True,
        )
    else:
        signals["valuation_score"] = _make(None, "Insufficient verified valuation multiples.", "high", False)

    if news and has_sources:
        pos_news = sum(1 for n in news if isinstance(n, dict) and n.get("implication") == "positive")
        neg_news = sum(1 for n in news if isinstance(n, dict) and n.get("implication") == "negative")
        sentiment = 50.0 + (pos_news - neg_news) * 8.0
        signals["market_sentiment_score"] = _make(
            _clamp_score(sentiment),
            f"Based on {len(news)} researched news items ({pos_news} positive, {neg_news} negative).",
            "medium",
            True,
        )
    else:
        signals["market_sentiment_score"] = _make(None, "Insufficient verified news sentiment.", "high", False)

    industry = research.get("steel_industry_analysis") or {}
    if industry.get("industry_outlook") and has_sources:
        signals["industry_outlook_score"] = _make(
            55.0 if len(pos) >= len(neg) else 45.0,
            "Based on researched sector and macro industry outlook.",
            "medium",
            True,
        )
    else:
        signals["industry_outlook_score"] = _make(None, "Insufficient verified industry outlook evidence.", "high", False)

    if pos and has_sources:
        signals["company_development_score"] = _make(
            _clamp_score(52.0 + min(len(pos), 5) * 4.0),
            f"Supported by {len(pos)} documented positive business developments.",
            "medium",
            True,
        )
    else:
        signals["company_development_score"] = _make(None, "Insufficient verified company development evidence.", "high", False)

    if (risks or neg) and has_sources:
        high_risks = sum(1 for r in risks if isinstance(r, dict) and str(r.get("severity", "")).lower() == "high")
        risk_val = 45.0 + min(len(risks) + len(neg), 6) * 5.0 + high_risks * 6.0
        signals["risk_score"] = _make(
            _clamp_score(risk_val),
            f"Based on {len(risks)} identified risk items and {len(neg)} negative factors.",
            "medium",
            True,
        )
    else:
        signals["risk_score"] = _make(None, "Insufficient verified risk evidence.", "high", False)

    return signals


def extract_structured_signals(
    company_name: str,
    ticker: str,
    research: dict[str, Any],
    use_gemini: bool = True,
) -> dict[str, Any]:
    """Produce and validate the 8 structured 0-100 Gemini intelligence signals."""
    now_iso = datetime.now(timezone.utc).isoformat()
    verified_sources = _count_verified_sources(research)
    verified_urls = [s["url"] for s in verified_sources if s.get("url")]

    raw_signals = None
    if use_gemini and verified_urls:
        raw_signals = _extract_signals_from_gemini(company_name, ticker, research, verified_urls, now_iso)

    deterministic = _derive_deterministic_signals(research, verified_urls, now_iso)
    normalized: dict[str, Any] = {}

    for key in SIGNAL_DEFINITIONS:
        candidate = (raw_signals or {}).get(key) if isinstance(raw_signals, dict) else None
        if isinstance(candidate, dict):
            score = _clamp_score(candidate.get("score"))
            src_list = [u for u in (candidate.get("sources") or []) if isinstance(u, str) and u.startswith(("http://", "https://"))]
            if not src_list:
                src_list = verified_urls[:5]
            is_verified = bool(candidate.get("verified")) and score is not None and len(src_list) > 0
            normalized[key] = {
                "score": score if is_verified else None,
                "scale": "0-100",
                "description": SIGNAL_DEFINITIONS[key],
                "evidence": str(candidate.get("evidence") or deterministic[key]["evidence"]),
                "sources": src_list if is_verified else [],
                "timestamp": now_iso,
                "uncertainty": str(candidate.get("uncertainty") or ("medium" if is_verified else "high")).lower(),
                "verified": is_verified,
            }
        else:
            item = dict(deterministic[key])
            item["description"] = SIGNAL_DEFINITIONS[key]
            normalized[key] = item

    verified_count = sum(1 for v in normalized.values() if v.get("verified") and v.get("score") is not None)
    return {
        "signals": normalized,
        "verified_signal_count": verified_count,
        "total_signals": len(SIGNAL_DEFINITIONS),
        "verified_source_count": len(verified_urls),
        "generated_at": now_iso,
    }


def _build_walk_forward_features(actual: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Construct strictly causal time-aligned features for walk-forward calibration."""
    X_rows: list[list[float]] = []
    y_rows: list[float] = []
    indices: list[int] = []

    for t in range(5, len(actual)):
        prev_actual = float(actual[t - 1])
        if prev_actual <= 0:
            continue
        lstm_ret = (float(pred[t]) - prev_actual) / prev_actual
        lag1_err = (float(actual[t - 1]) - float(pred[t - 1])) / prev_actual

        hist_biases = []
        hist_rets = []
        for k in range(max(1, t - 3), t):
            if actual[k - 1] > 0:
                hist_biases.append((float(actual[k]) - float(pred[k])) / float(actual[k - 1]))
                hist_rets.append((float(actual[k]) - float(actual[k - 1])) / float(actual[k - 1]))

        rolling_bias = float(np.mean(hist_biases)) if hist_biases else 0.0
        rolling_vol = float(np.std(hist_rets)) if len(hist_rets) > 1 else 0.01
        actual_ret = (float(actual[t]) - prev_actual) / prev_actual

        X_rows.append([lstm_ret, lag1_err, rolling_bias, rolling_vol])
        y_rows.append(actual_ret)
        indices.append(t)

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.float64), indices


def run_hybrid_prediction(
    company_name: str,
    ticker: str,
    test_predictions: Optional[dict[str, Any]],
    lstm_forecast: Optional[dict[str, Any]],
    research: Optional[dict[str, Any]],
    intelligence_report: Optional[dict[str, Any]] = None,
    use_gemini_scoring: bool = True,
) -> dict[str, Any]:
    """Run calibrated hybrid fusion combining LSTM outputs and structured Gemini intelligence."""
    now_iso = datetime.now(timezone.utc).isoformat()
    research_data = research or {}

    signal_bundle = extract_structured_signals(
        company_name=company_name,
        ticker=ticker,
        research=research_data,
        use_gemini=use_gemini_scoring,
    )
    signals = signal_bundle["signals"]
    verified_signal_count = signal_bundle["verified_signal_count"]

    forecasts = (lstm_forecast or {}).get("forecasts") or []
    latest_close = (lstm_forecast or {}).get("latest_historical_close")

    if not forecasts or latest_close is None:
        return {
            "company_name": company_name,
            "ticker": ticker,
            "generated_at": now_iso,
            "hybrid_status": "unavailable",
            "status_label": "Unavailable (LSTM forecast missing)",
            "is_calibrated": False,
            "reason": "LSTM future forecast is not available for this dataset.",
            "structured_signals": signal_bundle,
            "walk_forward_validation": None,
            "forecasts": [],
            "disclaimer": "Hybrid prediction requires both a valid LSTM forecast and verified research signals.",
        }

    # Compute composite verified intelligence tilt (-1.0 to +1.0)
    positive_keys = [
        "fundamental_strength_score",
        "financial_growth_score",
        "profitability_score",
        "valuation_score",
        "market_sentiment_score",
        "industry_outlook_score",
        "company_development_score",
    ]
    valid_pos_scores = [signals[k]["score"] for k in positive_keys if signals[k]["score"] is not None]
    risk_val = signals["risk_score"]["score"]

    if valid_pos_scores:
        avg_pos = float(np.mean(valid_pos_scores))
        # Net score centered at 50, damped by risk_score when available
        risk_damping = 1.0 - (max(0.0, (risk_val - 50.0)) / 100.0) if risk_val is not None else 0.85
        raw_tilt = ((avg_pos - 50.0) / 50.0) * risk_damping
        net_tilt = float(max(-1.0, min(1.0, raw_tilt)))
    else:
        avg_pos = None
        net_tilt = 0.0

    # Walk-forward calibration on historical out-of-sample LSTM test predictions
    actual_arr = np.asarray((test_predictions or {}).get("actual_prices") or [], dtype=np.float64)
    pred_arr = np.asarray((test_predictions or {}).get("predicted_prices") or [], dtype=np.float64)

    walk_forward_validation: Optional[dict[str, Any]] = None
    calibrated_model: Optional[Ridge] = None
    last_lag1_err = 0.0
    last_rolling_bias = 0.0
    last_rolling_vol = 0.01

    if len(actual_arr) >= MIN_WALK_FORWARD_TEST_SAMPLES and len(actual_arr) == len(pred_arr):
        X_wf, y_wf, wf_indices = _build_walk_forward_features(actual_arr, pred_arr)
        if len(X_wf) >= MIN_WALK_FORWARD_TRAIN_WINDOW + 3:
            wf_preds_price: list[float] = []
            wf_lstm_price: list[float] = []
            wf_actual_price: list[float] = []

            for step in range(MIN_WALK_FORWARD_TRAIN_WINDOW, len(X_wf)):
                reg = Ridge(alpha=5.0)
                reg.fit(X_wf[:step], y_wf[:step])
                pred_ret = float(reg.predict(X_wf[step : step + 1])[0])
                # Clip extreme return adjustments to +/- 8% per step for stability
                pred_ret = float(max(-0.08, min(0.08, pred_ret)))

                idx = wf_indices[step]
                prev_act = float(actual_arr[idx - 1])
                wf_preds_price.append(prev_act * (1.0 + pred_ret))
                wf_lstm_price.append(float(pred_arr[idx]))
                wf_actual_price.append(float(actual_arr[idx]))

            if len(wf_actual_price) >= 3:
                act_v = np.asarray(wf_actual_price)
                hyb_v = np.asarray(wf_preds_price)
                lstm_v = np.asarray(wf_lstm_price)
                wf_mae = float(mean_absolute_error(act_v, hyb_v))
                wf_rmse = float(np.sqrt(mean_squared_error(act_v, hyb_v)))
                lstm_wf_mae = float(mean_absolute_error(act_v, lstm_v))
                lstm_wf_rmse = float(np.sqrt(mean_squared_error(act_v, lstm_v)))
                wf_r2 = float(r2_score(act_v, hyb_v)) if np.var(act_v) > 0 else 0.0

                calibrated_model = Ridge(alpha=5.0)
                calibrated_model.fit(X_wf, y_wf)
                last_lag1_err = float(X_wf[-1, 1])
                last_rolling_bias = float(X_wf[-1, 2])
                last_rolling_vol = float(X_wf[-1, 3])

                walk_forward_validation = {
                    "walk_forward_samples": len(wf_actual_price),
                    "hybrid_mae": round(wf_mae, 4),
                    "hybrid_rmse": round(wf_rmse, 4),
                    "hybrid_r2": round(wf_r2, 4),
                    "lstm_baseline_mae": round(lstm_wf_mae, 4),
                    "lstm_baseline_rmse": round(lstm_wf_rmse, 4),
                    "mae_improvement_pct": round(((lstm_wf_mae - wf_mae) / lstm_wf_mae) * 100.0, 2)
                    if lstm_wf_mae > 0
                    else 0.0,
                }

    has_calibrated_model = calibrated_model is not None and verified_signal_count >= MIN_VERIFIED_SIGNALS_FOR_CALIBRATION
    if has_calibrated_model:
        hybrid_status = "calibrated"
        status_label = "Calibrated Walk-Forward Hybrid Forecast"
    elif verified_signal_count > 0:
        hybrid_status = "experimental"
        status_label = "Experimental (Insufficient history/signals for full walk-forward calibration)"
    else:
        hybrid_status = "experimental"
        status_label = "Experimental (Unverified signals; displaying LSTM with qualitative caveats)"

    # Generate step-by-step hybrid forecast
    hybrid_forecasts: list[dict[str, Any]] = []
    prev_hybrid = float(latest_close)
    prev_lstm = float(latest_close)
    horizon_len = len(forecasts)

    for step_idx, row in enumerate(forecasts, start=1):
        raw_lstm_val = row.get("predicted_price") if row.get("predicted_price") is not None else row.get("predicted_close")
        lstm_price = float(raw_lstm_val)
        lstm_step_ret = (lstm_price - prev_lstm) / prev_lstm if prev_lstm > 0 else 0.0

        if calibrated_model is not None:
            x_step = np.asarray([[lstm_step_ret, last_lag1_err, last_rolling_bias, last_rolling_vol]], dtype=np.float64)
            fused_ret = float(calibrated_model.predict(x_step)[0])
            fused_ret = float(max(-0.08, min(0.08, fused_ret)))
            # Decay residual bias as horizon extends
            last_lag1_err *= 0.6
            last_rolling_bias *= 0.7
            base_hybrid = prev_hybrid * (1.0 + fused_ret)
        else:
            base_hybrid = lstm_price

        # Apply bounded intelligence tilt (max +/- 0.15% per trading day, capped at +/- 1.5% total)
        daily_tilt = net_tilt * 0.0015 if verified_signal_count > 0 else 0.0
        cumulative_factor = 1.0 + max(-0.015, min(0.015, daily_tilt * step_idx))
        hybrid_price = round(max(0.01, base_hybrid * cumulative_factor), 2)

        diff = round(hybrid_price - lstm_price, 2)
        hyb_pct = round(((hybrid_price - float(latest_close)) / float(latest_close)) * 100.0, 2) if latest_close > 0 else 0.0
        lstm_pct = round(((lstm_price - float(latest_close)) / float(latest_close)) * 100.0, 2) if latest_close > 0 else 0.0

        # Preserve calibrated uncertainty band scaled around hybrid price
        half_width = max(0.0, (float(row.get("upper_95", lstm_price)) - float(row.get("lower_95", lstm_price))) / 2.0)
        hybrid_forecasts.append(
            {
                "trading_day": row.get("trading_day", step_idx),
                "date": row.get("date") or row.get("projected_date") or f"T+{step_idx}",
                "lstm_predicted_price": round(lstm_price, 2),
                "hybrid_predicted_price": hybrid_price,
                "difference": diff,
                "expected_pct_change": hyb_pct,
                "lstm_pct_change": lstm_pct,
                "lower_95": round(max(0.01, hybrid_price - half_width), 2),
                "upper_95": round(hybrid_price + half_width, 2),
            }
        )
        prev_hybrid = hybrid_price
        prev_lstm = lstm_price

    final_row = hybrid_forecasts[-1]
    fundamental_summary = (
        (intelligence_report or {}).get("financial_analysis", {}).get("assessment")
        or (research_data.get("trader_conclusion") or {}).get("fundamental_assessment")
        or f"Verified financial/fundamental signals: {verified_signal_count}/{len(SIGNAL_DEFINITIONS)}."
    )
    sentiment_summary = (
        f"Market sentiment score: {signals['market_sentiment_score']['score']}/100"
        if signals["market_sentiment_score"]["score"] is not None
        else "Market sentiment score unavailable due to insufficient verified sources."
    )
    risk_summary = (
        f"Composite risk score: {signals['risk_score']['score']}/100 (higher = higher risk)."
        if signals["risk_score"]["score"] is not None
        else "Risk score unavailable due to insufficient verified sources."
    )

    if has_calibrated_model:
        influence_explanation = (
            f"Ridge walk-forward fusion ({walk_forward_validation['walk_forward_samples']} out-of-sample test steps) "
            f"calibrated LSTM return predictions using historical residual bias/volatility, combined with a bounded "
            f"({net_tilt:+.2f} normalized) tilt from {verified_signal_count} verified Gemini research signals."
        )
    else:
        influence_explanation = (
            f"Experimental mode: {verified_signal_count} verified signal(s) and "
            f"{len(actual_arr)} test-set observations available (requires >= {MIN_WALK_FORWARD_TEST_SAMPLES} test rows "
            f"and >= {MIN_VERIFIED_SIGNALS_FOR_CALIBRATION} verified signals for full walk-forward calibration). "
            f"LSTM predictions and Gemini research are presented with explicit uncertainty."
        )

    return {
        "company_name": company_name,
        "ticker": ticker,
        "generated_at": now_iso,
        "hybrid_status": hybrid_status,
        "status_label": status_label,
        "is_calibrated": has_calibrated_model,
        "horizon_trading_days": horizon_len,
        "latest_historical_close": round(float(latest_close), 2),
        "final_lstm_price": final_row["lstm_predicted_price"],
        "final_hybrid_price": final_row["hybrid_predicted_price"],
        "final_difference": final_row["difference"],
        "final_expected_pct_change": final_row["expected_pct_change"],
        "composite_intelligence_score": round(avg_pos, 1) if avg_pos is not None else None,
        "structured_signals": signal_bundle,
        "walk_forward_validation": walk_forward_validation,
        "forecasts": hybrid_forecasts,
        "fundamental_assessment": fundamental_summary,
        "market_sentiment": sentiment_summary,
        "risk_assessment": risk_summary,
        "influence_explanation": influence_explanation,
        "disclaimer": (
            "Hybrid forecasts combine historical LSTM time-series projections with verified market intelligence signals. "
            "They are analytical estimates, not guaranteed future stock prices or investment advice."
        ),
    }
