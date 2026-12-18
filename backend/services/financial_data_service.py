"""Deterministic financial statement retrieval, structured extraction, and ratio calculation."""

import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger("research_pipeline")

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
SCREENER_BASE = "https://www.screener.in"


def _parse_numeric(text: Any) -> Optional[float]:
    """Parse an Indian/standard numeric string like '7,019.61', '-397.76', '38.6 %', '₹ 16,595 Cr.'."""
    if text is None:
        return None
    s = str(text).strip()
    if not s or s in {"-", "—", "NA", "N/A", "None"}:
        return None
    cleaned = re.sub(r"[₹,%Cr.\s]", "", s, flags=re.IGNORECASE)
    cleaned = cleaned.replace(",", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _clean_label(text: str) -> str:
    """Normalize table row labels by stripping trailing '+' or extra whitespace."""
    s = " ".join(text.replace("\xa0", " ").split())
    if s.endswith("+"):
        s = s[:-1].strip()
    return s


def _search_screener_company(company_name: str, ticker: str = "", bse_code: str = "") -> Optional[dict[str, str]]:
    """Search Screener.in for the matching listed company without substituting unrelated firms."""
    queries = []
    if ticker:
        queries.append(ticker)
    if bse_code:
        queries.append(bse_code)
    if company_name:
        queries.append(company_name)
        words = [w for w in re.split(r"\s+", company_name.strip()) if w.lower() not in {"limited", "ltd", "inc", "corp"}]
        if len(words) >= 2:
            queries.append(" ".join(words[:2]))
        if words and len(words[0]) >= 3:
            queries.append(words[0])
            if len(words[0]) >= 5:
                queries.append(words[0][:-1])

    headers = {"User-Agent": USER_AGENT}
    company_tokens = {
        w.lower()
        for w in re.split(r"[^A-Za-z0-9]+", company_name or "")
        if len(w) > 2 and w.lower() not in {"limited", "ltd", "mart", "india", "indian", "company", "industries"}
    }

    for q in queries:
        logger.info("[Stage 1 - Search Query (Screener)]: %s", q)
        try:
            resp = requests.get(f"{SCREENER_BASE}/api/company/search/", params={"q": q}, headers=headers, timeout=12)
            if resp.status_code != 200:
                continue
            items = resp.json()
            if not isinstance(items, list) or not items:
                continue

            for item in items:
                url = str(item.get("url") or "")
                name = str(item.get("name") or "")
                if not url.startswith("/company/"):
                    continue
                slug = url.strip("/").split("/")[1].upper()
                name_lower = name.lower()
                if ticker and slug == ticker.upper():
                    return {"name": name, "url": url}
                if bse_code and slug == bse_code:
                    return {"name": name, "url": url}
                if company_tokens and any(tok in name_lower or tok[:-1] in name_lower for tok in company_tokens if len(tok) >= 4):
                    return {"name": name, "url": url}
        except (requests.RequestException, ValueError):
            continue

    return None


def _parse_html_table(section: Any) -> dict[str, Any]:
    """Parse a Screener financial HTML table into headers and row dictionaries."""
    if not section:
        return {"periods": [], "rows": {}}
    table = section.find("table")
    if not table:
        return {"periods": [], "rows": {}}

    headers = [_clean_label(th.text) for th in table.select("thead th")]
    periods = headers[1:] if len(headers) > 1 else []
    rows: dict[str, list[dict[str, Any]]] = {}

    for tr in table.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        label = _clean_label(tds[0].text)
        if not label:
            continue
        # Handle long tooltip descriptions inside Screener labels (e.g. CFO/EBITDA)
        label = label.split("Share of operating")[0].strip()
        vals = []
        for idx, td in enumerate(tds[1:]):
            period = periods[idx] if idx < len(periods) else f"P{idx + 1}"
            raw_txt = " ".join(td.text.split())
            vals.append(
                {
                    "period": period,
                    "basis": "standalone" if "(S)" in period else "consolidated",
                    "raw": raw_txt,
                    "value": _parse_numeric(raw_txt),
                }
            )
        rows[label] = vals

    return {"periods": periods, "rows": rows}


def _find_row(rows: dict[str, list[dict[str, Any]]], candidates: list[str]) -> Optional[list[dict[str, Any]]]:
    """Find the first matching row by case-insensitive prefix/substring."""
    lower_map = {k.lower(): v for k, v in rows.items()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    for c in candidates:
        cl = c.lower()
        for k, v in lower_map.items():
            if cl in k:
                return v
    return None


def _make_metric(
    metric: str,
    label: str,
    value: Optional[float],
    unit: str,
    period: str,
    basis: str,
    source_name: str,
    source_url: str,
    verification_status: str,
    evidence: str,
    previous_value: Optional[float] = None,
    previous_period: Optional[str] = None,
) -> dict[str, Any]:
    growth_pct = None
    if value is not None and previous_value is not None and previous_value != 0:
        growth_pct = round(((value - previous_value) / abs(previous_value)) * 100.0, 2)

    return {
        "metric": metric,
        "label": label,
        "value": round(value, 2) if value is not None else None,
        "previous_value": round(previous_value, 2) if previous_value is not None else None,
        "previous_period": previous_period,
        "growth_pct": growth_pct,
        "unit": unit,
        "period": period,
        "basis": basis,
        "source_name": source_name,
        "source_url": source_url,
        "publication_date": period,
        "verification_status": verification_status if value is not None else "unavailable",
        "evidence": evidence if value is not None else "Not found in retrieved financial statements.",
    }


def retrieve_and_extract_financials(profile: dict[str, Any]) -> dict[str, Any]:
    """Retrieve and deterministically extract structured financials for the given company profile."""
    company_name = profile.get("company_name") or ""
    ticker = profile.get("ticker") or ""
    bse_code = profile.get("bse_code") or ""
    retrieved_at = datetime.now(timezone.utc).isoformat()

    match = _search_screener_company(company_name, ticker=ticker, bse_code=bse_code)
    if not match:
        return {
            "found": False,
            "retrieved_at": retrieved_at,
            "source_name": None,
            "source_url": None,
            "basis": "unknown",
            "top_ratios": {},
            "extracted_metrics": [],
            "tables": {},
            "official_documents": [],
            "error": f"No matching listed company financial page found for '{company_name}'.",
        }

    base_slug_url = f"{SCREENER_BASE}{match['url'].rstrip('/')}"
    headers = {"User-Agent": USER_AGENT}
    html = ""
    source_url = f"{base_slug_url}/consolidated/"
    basis = "consolidated"

    for candidate_url, candidate_basis in [
        (f"{base_slug_url}/consolidated/", "consolidated"),
        (f"{base_slug_url}/", "standalone"),
    ]:
        try:
            resp = requests.get(candidate_url, headers=headers, timeout=15)
            if resp.status_code == 200 and "<section id=\"quarters\"" in resp.text:
                soup_check = BeautifulSoup(resp.text, "html.parser")
                q_sec = soup_check.find("section", id="quarters")
                if q_sec and q_sec.find("tbody") and q_sec.select("section#quarters tbody tr"):
                    html = resp.text
                    source_url = candidate_url
                    basis = candidate_basis
                    break
                if not html:
                    html = resp.text
                    source_url = candidate_url
                    basis = candidate_basis
        except requests.RequestException:
            continue

    if not html:
        return {
            "found": False,
            "retrieved_at": retrieved_at,
            "source_name": "Screener.in",
            "source_url": source_url,
            "basis": basis,
            "top_ratios": {},
            "extracted_metrics": [],
            "tables": {},
            "official_documents": [],
            "error": "Unable to retrieve financial tables from source.",
        }

    soup = BeautifulSoup(html, "html.parser")
    source_name = f"Screener.in ({match['name']})"

    # 1. Top Valuation & Return Ratios
    top_ratios: dict[str, Any] = {}
    for li in soup.select("#top-ratios li"):
        name_el = li.find("span", class_="name")
        val_el = li.find("span", class_="value")
        if name_el and val_el:
            k = _clean_label(name_el.text)
            raw_v = " ".join(val_el.text.split())
            top_ratios[k] = {"raw": raw_v, "value": _parse_numeric(raw_v)}

    # 2. Financial Tables
    quarters = _parse_html_table(soup.find("section", id="quarters"))
    pnl = _parse_html_table(soup.find("section", id="profit-loss"))
    balance_sheet = _parse_html_table(soup.find("section", id="balance-sheet"))
    cash_flow = _parse_html_table(soup.find("section", id="cash-flow"))
    ratios = _parse_html_table(soup.find("section", id="ratios"))
    shareholding = _parse_html_table(soup.find("section", id="shareholding"))

    # 3. Official Documents / Filings links
    docs: list[dict[str, str]] = []
    doc_sec = soup.find("section", id="documents")
    if doc_sec:
        for a in doc_sec.select("a[href]")[:12]:
            href = a.get("href", "").strip()
            txt = " ".join(a.text.split())
            if href.startswith("http"):
                docs.append({"title": txt or "Official Document", "url": href})

    # 4. Build Structured Extracted Metrics (latest vs previous comparable period, same basis)
    metrics: list[dict[str, Any]] = []

    def _extract_latest_pair(table_data: dict[str, Any], row_candidates: list[str]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        row = _find_row(table_data["rows"], row_candidates)
        if not row:
            return None, None
        valid = [c for c in row if c["value"] is not None]
        if not valid:
            return None, None
        latest = valid[-1]
        # Find previous with same accounting basis
        prev = next((c for c in reversed(valid[:-1]) if c["basis"] == latest["basis"]), None)
        return latest, prev

    # Quarterly P&L metrics
    for m_key, m_label, candidates in [
        ("quarterly_revenue", "Quarterly Revenue (Sales)", ["Sales", "Revenue"]),
        ("quarterly_operating_profit", "Quarterly Operating Profit", ["Operating Profit", "Financing Profit"]),
        ("quarterly_net_profit", "Quarterly Net Profit (PAT)", ["Net Profit"]),
        ("quarterly_eps", "Quarterly EPS", ["EPS in Rs"]),
    ]:
        lat, prv = _extract_latest_pair(quarters, candidates)
        unit = "INR" if "eps" in m_key else "INR crore"
        metrics.append(
            _make_metric(
                metric=m_key,
                label=m_label,
                value=lat["value"] if lat else None,
                unit=unit,
                period=lat["period"] if lat else "N/A",
                basis=lat["basis"] if lat else basis,
                source_name=source_name,
                source_url=source_url,
                verification_status="verified_secondary",
                evidence=f"Quarterly Results -> {m_label} ({lat['period']})" if lat else "",
                previous_value=prv["value"] if prv else None,
                previous_period=prv["period"] if prv else None,
            )
        )

    # Annual P&L metrics
    for m_key, m_label, candidates in [
        ("annual_revenue", "Annual Revenue (Sales)", ["Sales", "Revenue"]),
        ("annual_operating_profit", "Annual Operating Profit", ["Operating Profit", "Financing Profit"]),
        ("annual_net_profit", "Annual Net Profit (PAT)", ["Net Profit"]),
        ("annual_pbt", "Annual Profit Before Tax", ["Profit before tax"]),
    ]:
        lat, prv = _extract_latest_pair(pnl, candidates)
        metrics.append(
            _make_metric(
                metric=m_key,
                label=m_label,
                value=lat["value"] if lat else None,
                unit="INR crore",
                period=lat["period"] if lat else "N/A",
                basis=lat["basis"] if lat else basis,
                source_name=source_name,
                source_url=source_url,
                verification_status="verified_secondary",
                evidence=f"Annual P&L -> {m_label} ({lat['period']})" if lat else "",
                previous_value=prv["value"] if prv else None,
                previous_period=prv["period"] if prv else None,
            )
        )

    # Balance Sheet & Cash Flow metrics
    for tbl, tbl_name, items in [
        (
            balance_sheet,
            "Balance Sheet",
            [
                ("equity_capital", "Equity Capital", ["Equity Capital"]),
                ("reserves", "Reserves & Surplus", ["Reserves"]),
                ("total_borrowings", "Total Borrowings (Debt)", ["Borrowings"]),
                ("total_assets", "Total Assets", ["Total Assets"]),
                ("total_liabilities", "Total Liabilities", ["Total Liabilities"]),
            ],
        ),
        (
            cash_flow,
            "Cash Flow",
            [
                ("operating_cash_flow", "Operating Cash Flow", ["Cash from Operating Activity"]),
                ("investing_cash_flow", "Investing Cash Flow", ["Cash from Investing Activity"]),
                ("financing_cash_flow", "Financing Cash Flow", ["Cash from Financing Activity"]),
                ("free_cash_flow", "Free Cash Flow", ["Free Cash Flow"]),
            ],
        ),
    ]:
        for m_key, m_label, candidates in items:
            lat, prv = _extract_latest_pair(tbl, candidates)
            metrics.append(
                _make_metric(
                    metric=m_key,
                    label=m_label,
                    value=lat["value"] if lat else None,
                    unit="INR crore",
                    period=lat["period"] if lat else "N/A",
                    basis=lat["basis"] if lat else basis,
                    source_name=source_name,
                    source_url=source_url,
                    verification_status="verified_secondary",
                    evidence=f"{tbl_name} -> {m_label} ({lat['period']})" if lat else "",
                    previous_value=prv["value"] if prv else None,
                    previous_period=prv["period"] if prv else None,
                )
            )

    # 5. Deterministic Ratio Calculations from extracted figures
    by_key = {m["metric"]: m for m in metrics}
    q_rev = by_key.get("quarterly_revenue", {})
    q_pat = by_key.get("quarterly_net_profit", {})
    q_op = by_key.get("quarterly_operating_profit", {})

    if q_rev.get("value") and q_pat.get("value") is not None and q_rev["period"] == q_pat["period"]:
        npm = (q_pat["value"] / q_rev["value"]) * 100.0
        metrics.append(
            _make_metric(
                metric="calculated_net_profit_margin",
                label="Net Profit Margin (Calculated)",
                value=npm,
                unit="%",
                period=q_rev["period"],
                basis=q_rev["basis"],
                source_name="Calculated from verified quarterly PAT / Revenue",
                source_url=source_url,
                verification_status="calculated",
                evidence=f"{q_pat['value']} / {q_rev['value']} * 100",
            )
        )

    if q_rev.get("value") and q_op.get("value") is not None and q_rev["period"] == q_op["period"]:
        opm = (q_op["value"] / q_rev["value"]) * 100.0
        metrics.append(
            _make_metric(
                metric="calculated_operating_margin",
                label="Operating Margin (Calculated)",
                value=opm,
                unit="%",
                period=q_rev["period"],
                basis=q_rev["basis"],
                source_name="Calculated from verified quarterly Operating Profit / Revenue",
                source_url=source_url,
                verification_status="calculated",
                evidence=f"{q_op['value']} / {q_rev['value']} * 100",
            )
        )

    eq = by_key.get("equity_capital", {})
    res = by_key.get("reserves", {})
    debt = by_key.get("total_borrowings", {})
    if (
        eq.get("value") is not None
        and res.get("value") is not None
        and debt.get("value") is not None
        and (eq["value"] + res["value"]) > 0
        and eq["period"] == debt["period"]
    ):
        total_eq = eq["value"] + res["value"]
        dte = debt["value"] / total_eq
        metrics.append(
            _make_metric(
                metric="calculated_debt_to_equity",
                label="Debt-to-Equity Ratio (Calculated)",
                value=dte,
                unit="x",
                period=debt["period"],
                basis=debt["basis"],
                source_name="Calculated from verified Borrowings / (Equity + Reserves)",
                source_url=source_url,
                verification_status="calculated",
                evidence=f"{debt['value']} / ({eq['value']} + {res['value']})",
            )
        )

    logger.info("[Stage 5 - Financial Metrics Extracted]: %d metrics from %s", len(metrics), source_url)
    return {
        "found": True,
        "matched_company": match["name"],
        "retrieved_at": retrieved_at,
        "source_name": source_name,
        "source_url": source_url,
        "basis": basis,
        "top_ratios": top_ratios,
        "extracted_metrics": metrics,
        "tables": {
            "quarters": quarters,
            "profit_loss": pnl,
            "balance_sheet": balance_sheet,
            "cash_flow": cash_flow,
            "ratios": ratios,
            "shareholding": shareholding,
        },
        "official_documents": docs,
    }
