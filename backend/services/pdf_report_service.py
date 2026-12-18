"""Professional PDF & JSON report generator for LSTM, Company Research, and Combined Intelligence."""

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0B192C")
BLUE = colors.HexColor("#2563EB")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER_GRAY = colors.HexColor("#CBD5E1")


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    """Safely escape text and wrap in a ReportLab Paragraph."""
    return Paragraph(escape(str(text if text is not None else "—")), style)


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "CoverTitle", parent=base["Title"], fontSize=24, leading=30, textColor=NAVY, spaceAfter=12
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub", parent=base["Normal"], fontSize=12, leading=18, textColor=SLATE, spaceAfter=8
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontSize=14, leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=6
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontSize=11, leading=15, textColor=BLUE, spaceBefore=10, spaceAfter=4
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontSize=9.5, leading=14, textColor=colors.HexColor("#0F172A"), spaceAfter=6
        ),
        "small": ParagraphStyle(
            "Small", parent=base["Normal"], fontSize=8.5, leading=12, textColor=SLATE, spaceAfter=4
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontSize=8.2, leading=11, textColor=colors.HexColor("#0F172A")
        ),
        "cell_bold": ParagraphStyle(
            "CellBold", parent=base["Normal"], fontSize=8.2, leading=11, textColor=NAVY, fontName="Helvetica-Bold"
        ),
    }


def _p_link(url: str, label: str, style: ParagraphStyle) -> Paragraph:
    """Create a clickable ReportLab hyperlink Paragraph."""
    safe_url = escape(url)
    safe_label = escape(label)
    return Paragraph(f'<link href="{safe_url}" color="#2563EB"><u>{safe_label}</u></link>', style)


def _make_table(rows: list[list[Any]], col_widths: list[float], styles: dict[str, ParagraphStyle]) -> Table:
    """Create a styled ReportLab table with wrapped cell paragraphs and clickable links."""
    formatted = []
    for r_idx, row in enumerate(rows):
        st = styles["cell_bold"] if r_idx == 0 else styles["cell"]
        row_cells = []
        for cell in row:
            if isinstance(cell, Paragraph):
                row_cells.append(cell)
            elif isinstance(cell, str) and cell.startswith(("http://", "https://")):
                row_cells.append(_p_link(cell, cell, st))
            else:
                row_cells.append(_p(cell, st))
        formatted.append(row_cells)

    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _add_cover_and_toc(
    story: list[Any],
    title: str,
    subtitle: str,
    company: str,
    analysis_id: str,
    generated_at: str,
    toc_items: list[str],
    styles: dict[str, ParagraphStyle],
    ticker: str = "",
    exchange: str = "",
    industry: str = "",
) -> None:
    """Append a structured cover page and table of contents."""
    story.append(Spacer(1, 0.8 * inch))
    story.append(_p("AI-POWERED STOCK PRICE PREDICTION AND MARKET INTELLIGENCE SYSTEM", styles["small"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(_p(title, styles["cover_title"]))
    story.append(_p(subtitle, styles["cover_sub"]))
    story.append(Spacer(1, 0.35 * inch))

    meta_rows = [
        ["Field", "Value"],
        ["Company", f"{company} ({ticker})" if ticker else company],
        ["Exchange / Industry", f"{exchange or '—'} | {industry or '—'}"],
        ["Analysis ID", analysis_id],
        ["Generated At (UTC)", generated_at],
    ]
    story.append(_make_table(meta_rows, [2.0 * inch, 4.4 * inch], styles))
    story.append(Spacer(1, 0.4 * inch))

    story.append(_p("Table of Contents", styles["h1"]))
    for idx, item in enumerate(toc_items, start=1):
        story.append(_p(f"{idx}. {item}", styles["body"]))
    story.append(PageBreak())


def _render_pdf_with_chrome(pdf_path: Path, story: list[Any], footer_title: str, generated_at: str) -> None:
    """Build PDF with page numbers and generation timestamp on content pages."""
    def _draw_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(SLATE)
        canvas.drawString(0.75 * inch, 0.5 * inch, f"{footer_title} | Generated: {generated_at[:19]}Z")
        canvas.drawRightString(A4[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.8 * inch,
    )
    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)


def _chart_actual_vs_pred_png(dates: list[str], actual: list[float], predicted: list[float]) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(6.4, 2.7), dpi=150)
    x = list(range(len(dates)))
    ax.plot(x, actual, label="Actual Close (INR)", color="#0B192C", linewidth=1.8)
    ax.plot(x, predicted, label="Predicted Close (INR)", color="#2563EB", linestyle="--", linewidth=1.8)
    if dates:
        step = max(1, len(dates) // 6)
        ax.set_xticks(x[::step])
        ax.set_xticklabels(dates[::step], rotation=20, fontsize=7)
    ax.set_title("Test Period: Actual vs. Predicted Closing Price", fontsize=10, fontweight="bold")
    ax.set_ylabel("Price (INR)", fontsize=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _chart_future_forecast_png(hist_dates: list[str], hist_close: list[float], forecasts: list[dict[str, Any]]) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(6.4, 2.7), dpi=150)
    fc_dates = [f["projected_date"] for f in forecasts]
    fc_vals = [f["predicted_close"] for f in forecasts]
    all_dates = hist_dates + fc_dates
    x_hist = list(range(len(hist_dates)))
    x_fc = list(range(max(0, len(hist_dates) - 1), len(all_dates)))
    y_fc = ([hist_close[-1]] if hist_close else []) + fc_vals

    ax.plot(x_hist, hist_close, label="Historical Close (INR)", color="#0B192C", linewidth=1.8)
    ax.plot(x_fc, y_fc, label="Future Forecast (INR)", color="#2563EB", linestyle="--", marker="o", markersize=3.5)
    if all_dates:
        step = max(1, len(all_dates) // 7)
        ax.set_xticks(list(range(0, len(all_dates), step)))
        ax.set_xticklabels(all_dates[::step], rotation=20, fontsize=7)
    ax.set_title("Historical Tail & Recursive Future Forecast", fontsize=10, fontweight="bold")
    ax.set_ylabel("Price (INR)", fontsize=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _chart_error_png(dates: list[str], errors: list[float]) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(6.4, 2.3), dpi=150)
    x = list(range(len(errors)))
    bar_colors = ["#2563EB" if e >= 0 else "#B91C1C" for e in errors]
    ax.bar(x, errors, color=bar_colors, width=0.8)
    ax.axhline(0, color="#0F172A", linewidth=0.8)
    if dates:
        step = max(1, len(dates) // 6)
        ax.set_xticks(x[::step])
        ax.set_xticklabels(dates[::step], rotation=20, fontsize=7)
    ax.set_title("Test-Set Prediction Error (Predicted - Actual, INR)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Error (INR)", fontsize=8)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    tmp.replace(path)


def generate_lstm_report_files(analysis_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    """Generate Report 1: LSTM Stock Price Prediction Report (JSON + PDF)."""
    json_path = analysis_dir / "lstm_prediction_report.json"
    pdf_path = analysis_dir / "lstm_prediction_report.pdf"
    _write_json(json_path, payload)

    styles = _build_styles()
    story: list[Any] = []
    gen_at = payload.get("generated_at", datetime.now(timezone.utc).isoformat())

    _add_cover_and_toc(
        story,
        title="LSTM Stock Price Prediction Report",
        subtitle="Quantitative Time-Series Forecasting & Evaluation",
        company=payload.get("company_name") or payload.get("company", "—"),
        ticker=payload.get("ticker", ""),
        exchange=payload.get("exchange", ""),
        industry=payload.get("industry", ""),
        analysis_id=payload.get("analysis_id", "—"),
        generated_at=gen_at,
        toc_items=[
            "Dataset Summary & Preprocessing Methodology",
            "LSTM Architecture & Model Configuration",
            "Training & Validation Summary",
            "Test-Set Evaluation Metrics & Charts",
            "Future Stock Price Forecast",
            "Prediction Error Analysis",
            "Model Limitations & Conclusion",
        ],
        styles=styles,
    )

    # 1. Dataset Summary & Preprocessing
    story.append(_p("1. Dataset Summary & Preprocessing Methodology", styles["h1"]))
    ds = payload.get("dataset_summary", {})
    ov = ds.get("overview", {})
    ps = ds.get("price_statistics", {})
    story.append(
        _make_table(
            [
                ["Metric", "Value"],
                ["Dataset Filename", payload.get("dataset_filename")],
                ["Date Range", f"{ov.get('start_date', '—')} to {ov.get('end_date', '—')}"],
                ["Total Records", ov.get("total_records")],
                ["Highest / Lowest Close (INR)", f"{ps.get('highest_close', '—')} / {ps.get('lowest_close', '—')}"],
                ["Latest Close (INR)", ps.get("latest_close")],
                ["Preprocessing", payload.get("preprocessing_summary", "Chronological sort, leakage-safe missing handling, MinMaxScaler fitted on training split only.")],
            ],
            [2.4 * inch, 4.0 * inch],
            styles,
        )
    )

    # 2. Architecture & Config
    story.append(_p("2. LSTM Architecture & Model Configuration", styles["h1"]))
    hp = payload.get("model_config", {})
    story.append(
        _make_table(
            [
                ["Parameter", "Value"],
                ["Architecture", "Input -> LSTM(64, return_seq=True) -> Dropout -> LSTM(32) -> Dropout -> Dense(16, relu) -> Dense(1)"],
                ["Lookback Window", hp.get("lookback_window")],
                ["Epochs / Batch Size", f"{hp.get('epochs')} / {hp.get('batch_size')}"],
                ["Learning Rate", hp.get("learning_rate")],
                ["Features -> Target", "Open, High, Low, Close, Volume -> Close"],
            ],
            [2.4 * inch, 4.0 * inch],
            styles,
        )
    )

    # 3. Training & Evaluation
    story.append(_p("3. Evaluation Metrics (Held-Out Chronological Test Set)", styles["h1"]))
    m = payload.get("evaluation_metrics", {})
    story.append(
        _make_table(
            [
                ["MAE (INR)", "RMSE (INR)", "MAPE (%)", "R² Score", "Test Samples"],
                [m.get("mae"), m.get("rmse"), m.get("mape"), m.get("r2"), m.get("test_samples")],
            ],
            [1.25 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.4 * inch],
            styles,
        )
    )

    charts_dir = analysis_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    tp = payload.get("test_predictions", {})
    if tp.get("dates") and tp.get("actual_prices"):
        story.append(Spacer(1, 0.15 * inch))
        img_buf = _chart_actual_vs_pred_png(tp["dates"], tp["actual_prices"], tp["predicted_prices"])
        (charts_dir / "actual_vs_predicted.png").write_bytes(img_buf.getvalue())
        img_buf.seek(0)
        story.append(Image(img_buf, width=6.2 * inch, height=2.6 * inch))

    # 4. Future Forecast
    story.append(_p("4. Future Stock Price Forecast", styles["h1"]))
    fc = payload.get("future_forecast", {})
    fc_rows = [["Trading Day", "Projected Date", "Predicted Close (INR)"]]
    for item in fc.get("forecasts", []):
        fc_rows.append([f"T+{item['trading_day']}", item["projected_date"], item["predicted_close"]])
    story.append(_make_table(fc_rows, [1.8 * inch, 2.3 * inch, 2.3 * inch], styles))

    hist_tail = fc.get("historical_tail", {})
    if hist_tail.get("dates") and fc.get("forecasts"):
        story.append(Spacer(1, 0.15 * inch))
        fc_img = _chart_future_forecast_png(hist_tail["dates"], hist_tail["close"], fc["forecasts"])
        (charts_dir / "future_forecast.png").write_bytes(fc_img.getvalue())
        fc_img.seek(0)
        story.append(Image(fc_img, width=6.2 * inch, height=2.6 * inch))

    # 5. Error Analysis & Limitations
    story.append(_p("5. Prediction Error Analysis & Model Limitations", styles["h1"]))
    if tp.get("dates") and tp.get("errors"):
        err_img = _chart_error_png(tp["dates"], tp["errors"])
        (charts_dir / "prediction_errors.png").write_bytes(err_img.getvalue())
        err_img.seek(0)
        story.append(Image(err_img, width=6.2 * inch, height=2.2 * inch))
    for lim in payload.get("limitations", []):
        story.append(_p(f"• {lim}", styles["body"]))
    story.append(_p("6. Conclusion", styles["h1"]))
    story.append(_p(payload.get("conclusion", ""), styles["body"]))

    _render_pdf_with_chrome(pdf_path, story, "LSTM Stock Price Prediction Report", gen_at)
    return pdf_path, json_path


def generate_research_report_files(analysis_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    """Generate Report 2: Company & Market Intelligence Research Report (JSON + PDF)."""
    json_path = analysis_dir / "company_research_report.json"
    pdf_path = analysis_dir / "company_research_report.pdf"
    _write_json(json_path, payload)

    styles = _build_styles()
    story: list[Any] = []
    gen_at = payload.get("retrieved_at", datetime.now(timezone.utc).isoformat())

    _add_cover_and_toc(
        story,
        title="Company & Market Intelligence Research Report",
        subtitle="Grounded Financial, Industry, Raw Material & Macro Research",
        company=payload.get("company_name") or payload.get("company", "—"),
        ticker=payload.get("ticker", ""),
        exchange=payload.get("exchange", ""),
        industry=payload.get("industry", ""),
        analysis_id=payload.get("analysis_id", "—"),
        generated_at=gen_at,
        toc_items=[
            "Company Profile & Business Segments",
            "Latest Financial Information",
            "Company News & Announcements",
            "Industry Analysis",
            "Input Cost & Global Economic Conditions",
            "Source References & Retrieval Metadata",
        ],
        styles=styles,
    )

    ov = payload.get("company_overview", {})
    story.append(_p("1. Company Profile & Business Segments", styles["h1"]))
    story.append(_p(ov.get("summary", "Not found in available sources."), styles["body"]))
    story.append(_p(f"Segments: {', '.join(ov.get('business_segments', [])) or '—'}", styles["small"]))
    story.append(_p(f"Major Developments: {ov.get('major_developments', '—')}", styles["body"]))

    fin = payload.get("financial_information", {})
    story.append(_p("2. Latest Financial Information", styles["h1"]))
    story.append(
        _make_table(
            [
                ["Metric", "Reported Value"],
                ["Reporting Period", fin.get("reporting_period")],
                ["Revenue", fin.get("revenue")],
                ["Net Profit / Loss", fin.get("net_profit_or_loss")],
                ["EBITDA", fin.get("ebitda")],
                ["Debt Position", fin.get("debt_position")],
                ["Cash Flow", fin.get("cash_flow")],
            ],
            [2.0 * inch, 4.4 * inch],
            styles,
        )
    )
    story.append(_p(fin.get("summary", ""), styles["body"]))

    story.append(_p("3. Recent Company News & Announcements", styles["h1"]))
    news_rows = [["Headline", "Published", "Source", "Summary"]]
    for n in payload.get("company_news", [])[:8]:
        news_rows.append([n.get("headline"), n.get("published_date"), n.get("source_name"), n.get("summary")])
    if len(news_rows) == 1:
        news_rows.append(["No recent news found", "—", "—", "—"])
    story.append(_make_table(news_rows, [1.8 * inch, 0.9 * inch, 1.2 * inch, 2.5 * inch], styles))

    ind = payload.get("steel_industry_analysis", {})
    raw = payload.get("raw_material_analysis", {})
    glob = payload.get("global_market_conditions", {})
    story.append(_p("4. Industry, Input Cost & Global Macro Analysis", styles["h1"]))
    story.append(_p(f"Domestic Market: {ind.get('indian_market_conditions') or ind.get('indian_market', '—')}", styles["body"]))
    story.append(_p(f"Global Demand & Supply: {ind.get('global_demand_supply') or ind.get('global_market', '—')}", styles["body"]))
    story.append(_p(f"Primary Input & Commodity Trends: {raw.get('iron_ore_trends') or raw.get('iron_ore_and_coking_coal', '—')} | {raw.get('coking_coal_trends', '—')}", styles["body"]))
    story.append(_p(f"Cost & Margin Impact: {raw.get('availability_and_cost_impact') or raw.get('cost_pressure_assessment', '—')}", styles["body"]))
    story.append(_p(f"Global Economic Conditions: {glob.get('macroeconomic_outlook') or glob.get('macro_and_rates', '—')}", styles["body"]))

    # Optional trader sections when present
    sf = payload.get("structured_financials") or {}
    if sf.get("found") and sf.get("extracted_metrics"):
        story.append(_p(f"5. Extracted Financial Statement Metrics ({sf.get('source_name', 'Verified Source')})", styles["h1"]))
        m_rows = [["Metric", "Value", "Prev Value", "Growth %", "Period", "Status"]]
        for m in sf["extracted_metrics"]:
            val_str = f"{m['value']} {m['unit']}" if m.get("value") is not None else "Unavailable"
            prev_str = f"{m['previous_value']} {m['unit']}" if m.get("previous_value") is not None else "—"
            gr_str = f"{m['growth_pct']}%" if m.get("growth_pct") is not None else "—"
            m_rows.append([m.get("label"), val_str, prev_str, gr_str, m.get("period"), m.get("verification_status")])
        story.append(_make_table(m_rows, [1.6 * inch, 1.0 * inch, 1.0 * inch, 0.7 * inch, 0.9 * inch, 1.2 * inch], styles))

    pnl = payload.get("profit_and_loss") or {}
    bs = payload.get("balance_sheet_and_debt") or {}
    cf = payload.get("cash_flow_analysis") or {}
    val = payload.get("valuation_analysis") or {}
    if pnl or bs or cf or val:
        story.append(_p("5. Profit & Loss, Balance Sheet, Cash Flow & Valuation", styles["h1"]))
        story.append(
            _make_table(
                [
                    ["Section", "Key Reported Metrics"],
                    ["Profit & Loss", f"EBIT: {pnl.get('operating_profit_ebit', '—')} | PAT: {pnl.get('net_profit_pat', '—')} | Margin: {pnl.get('net_margin_pct', '—')} | EPS: {pnl.get('eps', '—')}"],
                    ["Balance Sheet & Debt", f"Borrowings: {bs.get('total_borrowings', '—')} | D/E: {bs.get('debt_to_equity', '—')} | ROE: {bs.get('roe_pct', '—')} | ROCE: {bs.get('roce_pct', '—')}"],
                    ["Cash Flow", f"OCF: {cf.get('operating_cash_flow', '—')} | Capex: {cf.get('capex', '—')} | FCF: {cf.get('free_cash_flow', '—')}"],
                    ["Valuation", f"Price: {val.get('share_price', '—')} | MCap: {val.get('market_cap', '—')} | P/E: {val.get('pe_ratio', '—')} | P/B: {val.get('pb_ratio', '—')}"],
                ],
                [1.8 * inch, 4.6 * inch],
                styles,
            )
        )

    tc = payload.get("trader_conclusion") or {}
    if tc:
        story.append(_p("6. Trader-Oriented Research Conclusion", styles["h1"]))
        story.append(_p(f"Research Stance: {tc.get('stance', '—')} — {tc.get('stance_rationale', '')}", styles["body"]))
        story.append(_p(f"Business Strength: {tc.get('business_strength', '—')}", styles["body"]))
        story.append(_p(f"Financial Weakness / Risks: {tc.get('financial_weakness', '—')}", styles["body"]))

    story.append(_p("7. Traceable Source References", styles["h1"]))
    src_rows = [["Source Name", "Published Date", "Verification", "URL"]]
    for s in payload.get("sources", [])[:20]:
        src_rows.append([s.get("source_name"), s.get("published_date"), s.get("verification_status"), s.get("url") or "Unavailable"])
    story.append(_make_table(src_rows, [1.6 * inch, 1.0 * inch, 1.3 * inch, 2.5 * inch], styles))

    _render_pdf_with_chrome(pdf_path, story, "Company & Market Intelligence Research Report", gen_at)
    return pdf_path, json_path


def generate_combined_report_files(analysis_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    """Generate Report 3: Combined AI Stock Market Intelligence Report (JSON + PDF)."""
    json_path = analysis_dir / "combined_intelligence_report.json"
    pdf_path = analysis_dir / "combined_intelligence_report.pdf"
    _write_json(json_path, payload)

    styles = _build_styles()
    story: list[Any] = []
    gen_at = payload.get("generated_at", datetime.now(timezone.utc).isoformat())

    _add_cover_and_toc(
        story,
        title="Combined Hybrid AI Stock Analysis Report",
        subtitle="Calibrated Hybrid LSTM Forecasting + Grounded Gemini Market Intelligence",
        company=payload.get("company_name") or payload.get("company", "—"),
        ticker=payload.get("ticker", ""),
        exchange=payload.get("exchange", ""),
        industry=payload.get("industry", ""),
        analysis_id=payload.get("analysis_id", "—"),
        generated_at=gen_at,
        toc_items=[
            "Executive Summary & Overall Outlook",
            "Quantitative LSTM Results (Unmodified Output)",
            "Structured Gemini Intelligence Signals (0–100)",
            "Calibrated Hybrid Forecast vs LSTM Comparison",
            "Financial & Industry Intelligence",
            "Positive Factors, Negative Factors & Risk Assessment",
            "Gemini Interpretation of Forecast",
            "Limitations & Traceable Sources",
        ],
        styles=styles,
    )

    story.append(_p("1. Executive Summary & Overall Outlook", styles["h1"]))
    story.append(_p(payload.get("overall_outlook", "—"), styles["body"]))

    snap = payload.get("lstm_snapshot", {})
    m = snap.get("evaluation_metrics") or {}
    fc = (snap.get("latest_forecast") or {}).get("forecasts") or []
    story.append(_p("2. Quantitative LSTM Results (Unmodified Step 2 Output)", styles["h1"]))
    story.append(
        _make_table(
            [
                ["Latest Close (INR)", "MAE (INR)", "RMSE (INR)", "MAPE (%)", "R²"],
                [snap.get("latest_historical_close"), m.get("mae"), m.get("rmse"), m.get("mape"), m.get("r2")],
            ],
            [1.4 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch, 1.4 * inch],
            styles,
        )
    )
    if fc:
        fc_rows = [["Trading Day", "Projected Date", "LSTM Predicted Close (INR)"]]
        for item in fc:
            fc_rows.append([
                f"T+{item.get('trading_day')}",
                item.get("date") or item.get("projected_date") or "—",
                item.get("predicted_price") if item.get("predicted_price") is not None else item.get("predicted_close", "—"),
            ])
        story.append(Spacer(1, 0.1 * inch))
        story.append(_make_table(fc_rows, [1.8 * inch, 2.3 * inch, 2.3 * inch], styles))

    # Section 3: Structured Intelligence Signals (0-100)
    sig_bundle = payload.get("structured_signals") or {}
    signals = sig_bundle.get("signals") or {}
    story.append(_p("3. Structured Gemini Intelligence Signals (0–100)", styles["h1"]))
    if signals:
        sig_rows = [["Signal Dimension", "Score", "Verified", "Uncertainty", "Evidence"]]
        for s_key, s_val in signals.items():
            label = s_key.replace("_score", "").replace("_", " ").title()
            score_txt = f"{s_val.get('score')}/100" if s_val.get("score") is not None else "Unavailable"
            sig_rows.append([
                label,
                score_txt,
                "Yes" if s_val.get("verified") else "No",
                str(s_val.get("uncertainty", "high")).title(),
                s_val.get("evidence", "—"),
            ])
        story.append(_make_table(sig_rows, [1.4 * inch, 0.8 * inch, 0.7 * inch, 0.8 * inch, 2.7 * inch], styles))
    else:
        story.append(_p("Structured intelligence signals were not available.", styles["body"]))

    # Section 4: Calibrated Hybrid Forecast vs LSTM Comparison
    hybrid = payload.get("hybrid_prediction") or {}
    story.append(_p("4. Calibrated Hybrid Forecast vs LSTM Comparison", styles["h1"]))
    story.append(_p(f"Status: {hybrid.get('status_label', 'Unavailable')}", styles["body"]))
    if hybrid.get("influence_explanation"):
        story.append(_p(hybrid["influence_explanation"], styles["body"]))
    wf = hybrid.get("walk_forward_validation")
    if isinstance(wf, dict):
        story.append(
            _make_table(
                [
                    ["Walk-Forward Samples", "Hybrid MAE", "LSTM Baseline MAE", "Hybrid RMSE", "MAE Improvement (%)"],
                    [wf.get("walk_forward_samples"), wf.get("hybrid_mae"), wf.get("lstm_baseline_mae"), wf.get("hybrid_rmse"), wf.get("mae_improvement_pct")],
                ],
                [1.3 * inch, 1.2 * inch, 1.3 * inch, 1.2 * inch, 1.4 * inch],
                styles,
            )
        )
    hyb_fc = hybrid.get("forecasts") or []
    if hyb_fc:
        hyb_rows = [["Day", "Date", "LSTM (INR)", "Hybrid (INR)", "Diff", "Change (%)", "95% Band"]]
        for h_item in hyb_fc:
            hyb_rows.append([
                f"T+{h_item.get('trading_day')}",
                h_item.get("date", "—"),
                h_item.get("lstm_predicted_price", "—"),
                h_item.get("hybrid_predicted_price", "—"),
                h_item.get("difference", "—"),
                f"{h_item.get('expected_pct_change', 0):+}%",
                f"{h_item.get('lower_95', '—')} – {h_item.get('upper_95', '—')}",
            ])
        story.append(Spacer(1, 0.1 * inch))
        story.append(_make_table(hyb_rows, [0.55 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 0.7 * inch, 0.85 * inch, 1.45 * inch], styles))
    if hybrid.get("disclaimer"):
        story.append(_p(hybrid["disclaimer"], styles["small"]))

    fin = payload.get("financial_analysis", {})
    story.append(_p("5. Financial & Industry Intelligence", styles["h1"]))
    story.append(_p(f"Reporting Period: {fin.get('reporting_period', '—')} | Revenue: {fin.get('revenue', '—')} | Net Profit: {fin.get('net_profit_or_loss', '—')} | EBITDA: {fin.get('ebitda', '—')}", styles["body"]))
    ind = payload.get("steel_industry_analysis", {})
    story.append(_p(f"Industry Outlook: {ind.get('industry_outlook', '—')}", styles["body"]))
    raw = payload.get("raw_material_analysis", {})
    story.append(_p(f"Input & Operating Cost Pressure: {raw.get('cost_pressure_assessment', '—')}", styles["body"]))

    story.append(_p("6. Positive & Negative Factors & Risk Assessment", styles["h1"]))
    for pf in payload.get("positive_factors", []):
        story.append(_p(f"[+] {pf.get('factor')}: {pf.get('evidence')}", styles["body"]))
    for nf in payload.get("negative_factors", []):
        story.append(_p(f"[-] {nf.get('factor')}: {nf.get('evidence')}", styles["body"]))

    risk_rows = [["Category", "Severity", "Risk", "Evidence"]]
    for rk in payload.get("risk_assessment", []):
        risk_rows.append([rk.get("category"), rk.get("severity"), rk.get("risk"), rk.get("supporting_evidence")])
    if len(risk_rows) > 1:
        story.append(Spacer(1, 0.1 * inch))
        story.append(_make_table(risk_rows, [1.3 * inch, 0.8 * inch, 2.0 * inch, 2.3 * inch], styles))

    ctx = payload.get("lstm_forecast_context", {})
    story.append(_p("7. Gemini Qualitative Interpretation of Forecast", styles["h1"]))
    story.append(_p(ctx.get("interpretation", "—"), styles["body"]))
    story.append(_p(f"Alignment / Divergence: {ctx.get('alignment_or_divergence', '—')}", styles["body"]))

    story.append(_p("8. Limitations & Source References", styles["h1"]))
    for lim in payload.get("limitations", []):
        story.append(_p(f"• {lim}", styles["small"]))
    src_rows = [["Source", "Published", "Verification", "URL"]]
    for s in payload.get("sources", [])[:15]:
        url = s.get("url")
        url_cell = _p_link(url, url, styles["cell"]) if isinstance(url, str) and url.startswith(("http://", "https://")) else "Unavailable"
        src_rows.append([s.get("source_name"), s.get("published_date"), s.get("verification_status"), url_cell])
    story.append(_make_table(src_rows, [1.6 * inch, 1.0 * inch, 1.3 * inch, 2.5 * inch], styles))

    _render_pdf_with_chrome(pdf_path, story, "AI-Powered Stock Price Prediction and Market Intelligence System", gen_at)
    return pdf_path, json_path
