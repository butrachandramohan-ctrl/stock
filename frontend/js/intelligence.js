/**
 * Stock Research Dashboard logic (intelligence.html).
 */

let intelPollTimer = null;
let intelTechChart = null;
let activeCompanyCtx = { company: null, ticker: null, dataset_id: null };

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("runResearchBtn")?.addEventListener("click", () => startIntelJob("/intelligence/research", {
        company_name: activeCompanyCtx.company,
        ticker: activeCompanyCtx.ticker,
        dataset_id: activeCompanyCtx.dataset_id,
        force_refresh: true,
    }));
    document.getElementById("runAnalyzeBtn")?.addEventListener("click", () => startIntelJob("/intelligence/analyze", {
        company_name: activeCompanyCtx.company,
        ticker: activeCompanyCtx.ticker,
        dataset_id: activeCompanyCtx.dataset_id,
        force_refresh: false,
    }));
    loadIntelligenceState();
});

async function loadIntelligenceState() {
    try {
        const status = await apiRequest("/intelligence/status?test=true");
        updateGeminiBadge(status.gemini);

        activeCompanyCtx = {
            company: status.active_company || null,
            ticker: status.active_ticker || null,
            dataset_id: status.active_dataset_id || null,
        };

        if (activeCompanyCtx.company) {
            const label = activeCompanyCtx.ticker ? `${activeCompanyCtx.company} (${activeCompanyCtx.ticker})` : activeCompanyCtx.company;
            document.getElementById("intelPageTitle").textContent = `${label} — Equity Research`;
            document.getElementById("intelEmptyTitle").textContent = `Generate ${label} Stock Research`;
        } else {
            showIntelAlert("warning", "No company profile configured yet. Please upload a CSV and complete the Company Information form.");
        }

        const metaParts = [];
        if (status.research_retrieved_at) metaParts.push(`Research: ${formatTimestamp(status.research_retrieved_at)}`);
        if (status.report_generated_at) metaParts.push(`Report: ${formatTimestamp(status.report_generated_at)}`);
        if (metaParts.length > 0) {
            document.getElementById("intelMetaText").textContent = metaParts.join(" | ");
        }

        if (status.job?.status === "running") {
            setJobButtonsDisabled(true);
            showIntelAlert("info", `Running ${status.job.active_task}... This may take 15–45 seconds.`);
            pollIntelJob();
            return;
        }

        if (status.has_report) {
            const report = await apiRequest("/intelligence/report");
            renderIntelligenceReport(report);
        }
    } catch (err) {
        console.error("Failed to load intelligence state:", err);
    }
}

function updateGeminiBadge(gemini) {
    const badge = document.getElementById("geminiConfigBadge");
    if (!badge || !gemini) return;
    const conn = gemini.connection_test || {};
    if (gemini.configured && gemini.sdk_available && conn.connected) {
        badge.className = "badge badge-soft-success px-3 py-2";
        badge.textContent = `Gemini Ready (${gemini.model})`;
    } else if (!gemini.configured) {
        badge.className = "badge badge-soft-danger px-3 py-2";
        badge.textContent = "GEMINI_API_KEY Not Configured";
    } else {
        badge.className = "badge badge-soft-warning px-3 py-2";
        badge.textContent = `Gemini Error (${gemini.model})`;
        if (conn.error) showIntelAlert("warning", conn.error);
    }
}

function setJobButtonsDisabled(disabled) {
    document.getElementById("runResearchBtn").disabled = disabled;
    document.getElementById("runAnalyzeBtn").disabled = disabled;
}

function showIntelAlert(type, message) {
    const box = document.getElementById("intelJobAlert");
    box.className = `alert alert-${type} mt-3 mb-0 small`;
    box.textContent = message;
    box.classList.remove("d-none");
}

async function startIntelJob(endpoint, body) {
    setJobButtonsDisabled(true);
    showIntelAlert("info", "Starting Gemini equity research...");
    try {
        await apiRequest(endpoint, { method: "POST", body: JSON.stringify(body) });
        pollIntelJob();
    } catch (err) {
        setJobButtonsDisabled(false);
        showIntelAlert("danger", err.message);
    }
}

function pollIntelJob() {
    if (intelPollTimer) clearInterval(intelPollTimer);
    intelPollTimer = setInterval(async () => {
        try {
            const status = await apiRequest("/intelligence/status");
            const job = status.job || {};
            if (job.status === "running") return;

            clearInterval(intelPollTimer);
            intelPollTimer = null;
            setJobButtonsDisabled(false);

            if (job.status === "failed") {
                showIntelAlert("danger", job.error || "Intelligence task failed.");
                return;
            }

            if (job.active_task === "research") {
                showIntelAlert("success", "Company research completed. Click 'Generate Research Report' to synthesize with Technical & LSTM outputs.");
            } else {
                showIntelAlert("success", "Stock research report generated successfully.");
            }

            if (status.has_report) {
                const report = await apiRequest("/intelligence/report");
                renderIntelligenceReport(report);
            }
        } catch (err) {
            clearInterval(intelPollTimer);
            intelPollTimer = null;
            setJobButtonsDisabled(false);
            showIntelAlert("danger", err.message);
        }
    }, 2000);
}

function renderIntelligenceReport(r) {
    if (activeCompanyCtx.company && (r.company_name || r.company) !== activeCompanyCtx.company) {
        document.getElementById("intelReportContent")?.classList.add("d-none");
        document.getElementById("intelEmptyState")?.classList.remove("d-none");
        showIntelAlert(
            "danger",
            `Company mismatch: report is for "${r.company_name || r.company}" but active dataset is "${activeCompanyCtx.company}".`
        );
        return;
    }

    document.getElementById("intelEmptyState")?.classList.add("d-none");
    document.getElementById("intelReportContent")?.classList.remove("d-none");

    // Enable PDF/JSON export links
    const pdfBtn = document.getElementById("dlResearchReportPdf");
    const jsonBtn = document.getElementById("dlResearchReportJson");
    if (pdfBtn && jsonBtn) {
        pdfBtn.href = `${AppConfig.apiBase}/intelligence/report/pdf`;
        jsonBtn.href = `${AppConfig.apiBase}/intelligence/report/json`;
        pdfBtn.classList.remove("disabled");
        jsonBtn.classList.remove("disabled");
    }

    const compLabel = r.ticker ? `${r.company_name || r.company} (${r.ticker})` : (r.company_name || r.company || "—");
    document.getElementById("overviewCompanyBadge").textContent = compLabel;
    document.getElementById("reportOverallOutlook").textContent = r.overall_outlook || "—";
    document.getElementById("reportInfoAsOf").textContent = formatTimestamp(r.information_as_of);
    document.getElementById("reportGeneratedAt").textContent = formatTimestamp(r.generated_at);
    document.getElementById("reportModelUsed").textContent = r.model_used || "—";

    const tc = r.trader_conclusion || {};
    document.getElementById("traderConclusionBox").innerHTML = `
        <div class="col-md-3"><div class="p-2 bg-light border rounded"><div class="text-muted">Research Stance</div><div class="fw-bold text-primary">${esc(tc.stance || "Neutral")}</div></div></div>
        <div class="col-md-9"><div class="p-2 bg-light border rounded"><div class="text-muted">Stance Rationale</div><div>${esc(tc.stance_rationale || r.overall_outlook || "—")}</div></div></div>
        <div class="col-md-6"><strong>Business Strength:</strong> ${esc(tc.business_strength || "—")}</div>
        <div class="col-md-6"><strong>Financial Weakness:</strong> ${esc(tc.financial_weakness || "—")}</div>
    `;

    const ov = r.company_overview || {};
    document.getElementById("overviewPositionSummary").textContent = ov.current_position_summary || ov.summary || "—";
    document.getElementById("overviewSegments").textContent = Array.isArray(ov.business_segments) ? ov.business_segments.join(", ") : "—";
    document.getElementById("overviewDevelopments").textContent = ov.key_developments || ov.major_developments || "—";

    const fin = r.financial_analysis || {};
    document.getElementById("finReportingPeriod").textContent = fin.reporting_period || "—";
    document.getElementById("finRevenue").textContent = fin.revenue || "Not available from verified sources.";
    document.getElementById("finNetProfit").textContent = fin.net_profit_or_loss || "Not available from verified sources.";
    document.getElementById("finEbitda").textContent = fin.ebitda || "Not available from verified sources.";
    document.getElementById("finDebtCash").textContent = fin.debt_and_cash_flow || "Not available from verified sources.";
    document.getElementById("finAssessment").textContent = fin.assessment || "";

    renderKeyValueBox("pnlBox", r.profit_and_loss, [
        ["Reporting Period", "reporting_period"],
        ["Gross Profit", "gross_profit"],
        ["Operating Profit (EBIT)", "operating_profit_ebit"],
        ["EBITDA", "ebitda"],
        ["Profit Before Tax", "profit_before_tax"],
        ["Net Profit (PAT)", "net_profit_pat"],
        ["Operating Margin", "operating_margin_pct"],
        ["Net Margin", "net_margin_pct"],
        ["EPS", "eps"],
        ["Multi-Year Trend", "multi_year_trend"],
    ]);

    renderKeyValueBox("balanceSheetBox", r.balance_sheet_and_debt, [
        ["Total Assets", "total_assets"],
        ["Total Liabilities", "total_liabilities"],
        ["Total Borrowings", "total_borrowings"],
        ["Cash & Equivalents", "cash_and_equivalents"],
        ["Working Capital / Inventory", "working_capital_and_inventory"],
        ["ROE (%)", "roe_pct"],
        ["ROCE (%)", "roce_pct"],
        ["Debt-to-Equity", "debt_to_equity"],
        ["Interest Coverage", "interest_coverage"],
        ["Current Ratio", "current_ratio"],
    ]);

    renderKeyValueBox("cashFlowBox", r.cash_flow_analysis, [
        ["Reporting Period", "reporting_period"],
        ["Operating Cash Flow", "operating_cash_flow"],
        ["Investing Cash Flow", "investing_cash_flow"],
        ["Financing Cash Flow", "financing_cash_flow"],
        ["Capex", "capex"],
        ["Free Cash Flow", "free_cash_flow"],
        ["Cash Conversion Quality", "cash_conversion_quality"],
    ]);

    renderKeyValueBox("valuationBox", r.valuation_analysis, [
        ["Share Price", "share_price"],
        ["Market Cap", "market_cap"],
        ["P/E Ratio", "pe_ratio"],
        ["P/B Ratio", "pb_ratio"],
        ["Book Value / Share", "book_value_per_share"],
        ["Dividend Yield", "dividend_yield"],
        ["52-Week High / Low", "week_52_high_low"],
        ["Interpretation", "valuation_interpretation"],
    ]);

    // Competitors table
    renderStructuredFinancials(r.structured_financials);
    const peers = r.competitor_comparison || [];
    document.getElementById("competitorsBody").innerHTML = peers.length
        ? peers.map((p) => `<tr><td class="fw-semibold">${esc(p.competitor_name)} (${esc(p.ticker)})</td><td>${esc(p.market_cap)}</td><td>${esc(p.pe_ratio)}</td><td>${esc(p.revenue_growth)}</td><td>${esc(p.operating_margin)}</td><td>${esc(p.roe)}</td><td>${esc(p.debt_to_equity)}</td></tr>`).join("")
        : '<tr><td colspan="7" class="text-center text-muted py-3">No peer comparison data returned.</td></tr>';

    // Technical Analysis
    renderTechnicalSection(r.technical_analysis);

    const ind = r.steel_industry_analysis || {};
    const glob = r.global_market_analysis || {};
    const raw = r.raw_material_analysis || {};
    document.getElementById("indIndian").textContent = ind.indian_market || ind.indian_market_conditions || "—";
    document.getElementById("indGlobal").textContent = ind.global_market || ind.global_demand_supply || "—";
    document.getElementById("indPolicy").textContent = ind.policy_and_competition || "—";
    document.getElementById("rawMaterials").textContent = raw.iron_ore_and_coking_coal || raw.iron_ore_trends || "—";
    document.getElementById("rawCostPressure").textContent = raw.cost_pressure_assessment || "—";
    document.getElementById("globalMacro").textContent = `${glob.macro_and_rates || ""} ${glob.currency_and_trade || ""}`.trim() || "—";

    renderFactorList("positiveFactorsList", r.positive_factors, "text-success");
    renderFactorList("negativeFactorsList", r.negative_factors, "text-danger");

    // Step 2 LSTM Snapshot
    const snap = r.lstm_snapshot || {};
    const snapBox = document.getElementById("lstmSnapshotBox");
    if (!snap.has_trained_model) {
        snapBox.innerHTML = '<div class="text-muted">No trained LSTM model found for this dataset yet.</div>';
    } else {
        const m = snap.evaluation_metrics || {};
        const fc = snap.latest_forecast?.forecasts || [];
        const finalFc = fc.length ? fc[fc.length - 1] : null;
        snapBox.innerHTML = `
            <div><strong>Latest Close:</strong> ${formatCurrencyINR(snap.latest_historical_close)} (${snap.latest_historical_date || "—"})</div>
            <div><strong>Dataset Range:</strong> ${snap.dataset_date_range?.start || "—"} to ${snap.dataset_date_range?.end || "—"}</div>
            <div><strong>Test Metrics:</strong> MAE ${formatCurrencyINR(m.mae)} | RMSE ${formatCurrencyINR(m.rmse)} | MAPE ${m.mape !== null ? formatNumber(m.mape, 2) + "%" : "—"} | R² ${m.r2 ?? "—"}</div>
            ${finalFc ? `<div class="mt-2"><strong>Latest Forecast (${snap.latest_forecast.horizon_trading_days}d):</strong> ${formatCurrencyINR(finalFc.predicted_close)} by ${finalFc.projected_date}</div>` : '<div class="mt-2 text-muted">No future forecast generated yet.</div>'}
        `;
    }

    const ctx = r.lstm_forecast_context || {};
    document.getElementById("lstmInterpretation").textContent = ctx.interpretation || "—";
    document.getElementById("lstmAlignment").textContent = ctx.alignment_or_divergence || "—";
    document.getElementById("lstmCaveatsList").innerHTML = (ctx.key_caveats || []).map((c) => `<li>${esc(c)}</li>`).join("");

    document.getElementById("riskAssessmentList").innerHTML = (r.risk_assessment || [])
        .map((item) => `<div class="border-bottom pb-2 mb-2"><div class="d-flex justify-content-between"><strong>${esc(item.category)}</strong><span class="badge bg-secondary-subtle text-dark">${esc(item.severity)}</span></div><div>${esc(item.risk)}</div><div class="text-muted mt-1">${esc(item.supporting_evidence)}</div></div>`)
        .join("") || '<div class="text-muted">No risks reported.</div>';

    document.getElementById("companyNewsList").innerHTML = (r.company_news || [])
        .map((n) => `<div class="border-bottom pb-2 mb-2"><div class="fw-semibold">${esc(n.headline)}</div><div class="text-muted">${esc(n.source_name)} &bull; ${esc(n.published_date || "—")}</div><div class="mt-1">${esc(n.summary)}</div>${n.source_url ? `<a href="${esc(n.source_url)}" target="_blank" rel="noopener noreferrer">Read Source &rarr;</a>` : ""}</div>`)
        .join("") || '<div class="text-muted">No recent news items available.</div>';

    document.getElementById("limitationsList").innerHTML = (r.limitations || []).map((l) => `<li>${esc(l)}</li>`).join("");
    document.getElementById("sourcesTableBody").innerHTML = (r.sources || [])
        .map((s) => `<tr><td>${s.url ? `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.source_name)}</a>` : esc(s.source_name)}</td><td>${esc(s.published_date || "—")}</td><td>${s.verified ? '<span class="badge badge-soft-success">Verified</span>' : '<span class="badge badge-soft-warning">Unverified</span>'}</td><td>${esc(s.staleness_note || "—")}</td></tr>`)
        .join("");
}

function renderStructuredFinancials(sf) {
    const tbody = document.getElementById("structuredMetricsBody");
    const linkEl = document.getElementById("finSourceLink");
    if (!tbody) return;

    if (linkEl) {
        if (sf?.found && sf?.source_url) {
            linkEl.href = sf.source_url;
            linkEl.textContent = `${sf.source_name || "Financial Source"} →`;
            linkEl.classList.remove("d-none");
        } else {
            linkEl.classList.add("d-none");
        }
    }

    const items = sf?.extracted_metrics || [];
    if (!items.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="text-center text-muted py-3">No structured financial metrics extracted.</td></tr>';
        return;
    }

    const statusBadge = (st) => {
        if (st === "verified_primary" || st === "verified_secondary") return `<span class="badge badge-soft-success">${esc(st)}</span>`;
        if (st === "calculated") return `<span class="badge badge-soft-blue">${esc(st)}</span>`;
        return `<span class="badge badge-soft-warning">${esc(st)}</span>`;
    };

    tbody.innerHTML = items
        .map((m) => {
            const val = m.value !== null && m.value !== undefined ? `${formatNumber(m.value, 2)} ${esc(m.unit)}` : "Unavailable";
            const prev = m.previous_value !== null && m.previous_value !== undefined ? `${formatNumber(m.previous_value, 2)} ${esc(m.unit)}` : "—";
            const gr = m.growth_pct !== null && m.growth_pct !== undefined
                ? `<span class="${m.growth_pct >= 0 ? "text-success" : "text-danger"} fw-semibold">${m.growth_pct >= 0 ? "+" : ""}${m.growth_pct}%</span>`
                : "—";
            return `<tr>
                <td class="fw-semibold">${esc(m.label)}</td>
                <td class="text-end">${val}</td>
                <td class="text-end">${prev}</td>
                <td class="text-end">${gr}</td>
                <td>${esc(m.period || "—")}</td>
                <td>${esc(m.basis || "—")}</td>
                <td>${statusBadge(m.verification_status)}</td>
            </tr>`;
        })
        .join("");
}

function renderKeyValueBox(elId, obj, fields) {
    const el = document.getElementById(elId);
    if (!el) return;
    if (!obj || typeof obj !== "object") {
        el.innerHTML = '<div class="text-muted">Not available from verified sources.</div>';
        return;
    }
    el.innerHTML = fields
        .map(([label, key]) => `<div class="d-flex justify-content-between border-bottom py-1 gap-2"><span class="text-muted">${label}</span><span class="fw-semibold text-end">${esc(obj[key] || "Not available from verified sources.")}</span></div>`)
        .join("");
}

function renderTechnicalSection(tech) {
    const box = document.getElementById("technicalSummaryBox");
    if (!tech) {
        if (box) box.innerHTML = '<div class="text-muted">Upload and preprocess a CSV dataset to compute technical indicators.</div>';
        return;
    }
    const ind = tech.latest_indicators || {};
    const tr = tech.trends_and_levels || {};
    box.innerHTML = `
        <div class="mb-2 text-muted">${esc(tech.disclaimer)}</div>
        <div class="d-flex justify-content-between border-bottom py-1"><span>Latest Close</span><strong>${formatCurrencyINR(ind.latest_close)}</strong></div>
        <div class="d-flex justify-content-between border-bottom py-1"><span>SMA 20 / SMA 50</span><strong>${formatCurrencyINR(ind.sma_20)} / ${formatCurrencyINR(ind.sma_50)}</strong></div>
        <div class="d-flex justify-content-between border-bottom py-1"><span>RSI (14) / ATR (14)</span><strong>${ind.rsi_14 ?? "—"} / ${ind.atr_14 ?? "—"}</strong></div>
        <div class="d-flex justify-content-between border-bottom py-1"><span>Short / Medium Trend</span><strong>${esc(tr.short_term_trend)} / ${esc(tr.medium_term_trend)}</strong></div>
        <div class="d-flex justify-content-between border-bottom py-1"><span>20d Support / Resistance</span><strong>${formatCurrencyINR(tr.support_20d)} / ${formatCurrencyINR(tr.resistance_20d)}</strong></div>
        <div class="d-flex justify-content-between py-1"><span>Max Drawdown</span><strong class="text-danger">${ind.max_drawdown_pct ?? "—"}%</strong></div>
    `;

    const ctx = document.getElementById("intelTechChart")?.getContext("2d");
    const s = tech.series || {};
    if (ctx && s.dates?.length) {
        if (intelTechChart) intelTechChart.destroy();
        intelTechChart = new Chart(ctx, {
            type: "line",
            data: {
                labels: s.dates,
                datasets: [
                    { label: "Close (₹)", data: s.close, borderColor: "#0b192c", borderWidth: 2, pointRadius: 0 },
                    { label: "SMA 20", data: s.sma_20, borderColor: "#2563eb", borderWidth: 1.5, pointRadius: 0 },
                    { label: "SMA 50", data: s.sma_50, borderColor: "#0f766e", borderWidth: 1.5, pointRadius: 0 },
                ],
            },
            options: { responsive: true, maintainAspectRatio: false, scales: { x: { ticks: { maxTicksLimit: 8 } } } },
        });
    }
}

function renderFactorList(elId, items, titleClass) {
    const el = document.getElementById(elId);
    if (!el) return;
    if (!items || !items.length) {
        el.innerHTML = '<li class="list-group-item px-0 text-muted">None reported.</li>';
        return;
    }
    el.innerHTML = items
        .map((f) => `<li class="list-group-item px-0"><div class="fw-semibold ${titleClass}">${esc(f.factor || "")}</div><div>${esc(f.evidence || "")}</div></li>`)
        .join("");
}

function esc(val) {
    return String(val ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}
