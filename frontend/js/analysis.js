/**
 * Automated Complete Analysis & Downloadable Reports UI (analysis.html).
 */

let activeAnalysisId = null;
let analysisPollTimer = null;
let activeProfile = null;
let hasActiveDataset = false;
let confirmedLookbackWindow = null;

const STEP_LABELS = {
    dataset_validation: "Dataset validation",
    data_preprocessing: "Data preprocessing",
    model_training: "Model training / loading",
    model_evaluation: "Model evaluation",
    future_forecasting: "Future forecasting",
    report_generation: "Report generation",
    company_research: "Company research",
    financial_analysis: "Financial analysis",
    news_research: "News research",
    industry_analysis: "Industry analysis",
    raw_material_research: "Raw material research",
    global_market_analysis: "Global market analysis",
    collecting_lstm_results: "Collecting LSTM results",
    collecting_market_intelligence: "Collecting market intelligence",
    gemini_forecast_interpretation: "Gemini forecast interpretation",
    hybrid_prediction: "Hybrid prediction",
    final_report_generation: "Final report generation",
};

const ACTIVE_ANALYSIS_STORAGE_KEY = "activeAnalysisId";
const MAX_POLL_RETRIES = 5;
const POLL_INTERVAL_MS = 2000;
let pollConsecutiveErrors = 0;

function stopPollingStatus() {
    if (analysisPollTimer) {
        clearTimeout(analysisPollTimer);
        analysisPollTimer = null;
    }
    pollConsecutiveErrors = 0;
}

function setActiveAnalysisId(id) {
    activeAnalysisId = id || null;
    if (activeAnalysisId) {
        sessionStorage.setItem(ACTIVE_ANALYSIS_STORAGE_KEY, activeAnalysisId);
    } else {
        sessionStorage.removeItem(ACTIVE_ANALYSIS_STORAGE_KEY);
    }
    const badgeEl = document.getElementById("activeAnalysisIdBadge");
    if (badgeEl) badgeEl.textContent = activeAnalysisId ? `Analysis ID: ${activeAnalysisId}` : "Analysis ID: —";
}

function resetStatusDisplay() {
    renderStatus({
        analysis_id: "",
        pipelines: {
            lstm: { status: "pending", progress_percent: 0, steps: {} },
            research: { status: "pending", progress_percent: 0, steps: {} },
            combined: { status: "pending", progress_percent: 0, steps: {} },
        },
        reports: {},
    });
}

function showAnalysisAlert(type, message) {
    const alertBox = document.getElementById("analysisStartAlert");
    if (!alertBox) return;
    alertBox.className = `alert alert-${type} mt-3 mb-0 small`;
    alertBox.textContent = message;
    alertBox.classList.remove("d-none");
}

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("startCompleteAnalysisBtn")?.addEventListener("click", startCompleteAnalysis);
    document.getElementById("retryLstmBtn")?.addEventListener("click", () => retryPipeline("lstm"));
    document.getElementById("retryResearchBtn")?.addEventListener("click", () => retryPipeline("research"));
    syncActiveCompanyFromDataset();
    loadPreviousRuns();

    const params = new URLSearchParams(window.location.search);
    const savedId = params.get("analysis_id") || sessionStorage.getItem(ACTIVE_ANALYSIS_STORAGE_KEY);
    if (savedId) {
        window.selectRun(savedId);
    }
});

async function syncActiveCompanyFromDataset() {
    const startBtn = document.getElementById("startCompleteAnalysisBtn");
    const banner = document.getElementById("missingProfileBanner");
    const compEl = document.getElementById("analysisCompanyDisplay");
    const indEl = document.getElementById("analysisIndustryDisplay");

    try {
        const sum = await apiRequest("/dataset/summary");
        hasActiveDataset = Boolean(sum.has_dataset);
        if (!sum.has_dataset || !sum.has_company_profile || !sum.company_profile) {
            activeProfile = null;
            if (compEl) compEl.textContent = "Not Configured";
            if (indEl) indEl.textContent = "Complete Company Information form first";
            banner?.classList.remove("d-none");
            if (startBtn) startBtn.disabled = true;
            return;
        }
        activeProfile = sum.company_profile;
        banner?.classList.add("d-none");
        if (startBtn) startBtn.disabled = false;
        if (compEl) compEl.textContent = `${activeProfile.company_name} (${activeProfile.ticker || "—"})`;
        if (indEl) indEl.textContent = `${activeProfile.exchange || "—"} | ${activeProfile.industry || "—"}`;
        const dsEl = document.getElementById("analysisDatasetDisplay");
        const dsRangeEl = document.getElementById("analysisDatasetRange");
        const ov = (sum.summary || {}).overview || {};
        if (dsEl) dsEl.textContent = sum.original_filename || "Active Dataset";
        if (dsRangeEl) dsRangeEl.textContent = ov.start_date && ov.end_date ? `${ov.start_date} → ${ov.end_date} (${ov.total_records || 0} rows)` : `${sum.status || "uploaded"}`;

        // Check if default lookback=60 fits the uploaded dataset; if not, notify and offer 1-click confirmation
        try {
            const cfgRes = await apiRequest("/model/config");
            const f = cfgRes.dataset_feasibility;
            if (f && !f.is_feasible && f.recommended_lookback) {
                const alertBox = document.getElementById("analysisStartAlert");
                alertBox.className = "alert alert-warning mt-3 mb-0 small";
                alertBox.innerHTML = `${f.message} <button type="button" id="confirmRecLookbackBtn" class="btn btn-warning btn-sm py-0 px-2 ms-2 fw-semibold">Confirm Lookback = ${f.recommended_lookback} Days</button>`;
                alertBox.classList.remove("d-none");
                if (startBtn) startBtn.disabled = true;
                document.getElementById("confirmRecLookbackBtn")?.addEventListener("click", () => {
                    confirmedLookbackWindow = f.recommended_lookback;
                    alertBox.className = "alert alert-success mt-3 mb-0 small";
                    alertBox.textContent = `Confirmed adaptive lookback window: ${confirmedLookbackWindow} trading days (${f.usable_rows} usable rows).`;
                    if (startBtn) startBtn.disabled = false;
                });
            }
        } catch {
            // Ignore if dataset not yet preprocessed
        }
    } catch {
        // Ignore if backend offline
    }
}

async function startCompleteAnalysis() {
    const btn = document.getElementById("startCompleteAnalysisBtn");
    const alertBox = document.getElementById("analysisStartAlert");
    const horizonEl = document.getElementById("analysisHorizon");
    const retrainEl = document.getElementById("forceRetrainCheck");
    const refreshEl = document.getElementById("forceRefreshResearchCheck");

    const showValidationError = (msg) => {
        if (alertBox) {
            alertBox.className = "alert alert-danger mt-3 mb-0 small";
            alertBox.textContent = msg;
            alertBox.classList.remove("d-none");
        } else {
            alert(msg);
        }
    };

    if (!hasActiveDataset) {
        showValidationError("Please upload and preprocess a stock CSV dataset before starting Complete Analysis.");
        return;
    }
    if (!activeProfile || !activeProfile.company_name) {
        showValidationError("Please select and save a Company Information profile before starting Complete Analysis.");
        return;
    }

    const forecastHorizon = Number(horizonEl?.value);
    if (!Number.isInteger(forecastHorizon) || forecastHorizon < 1 || forecastHorizon > 60) {
        showValidationError("Please select a valid forecast horizon between 1 and 60 trading days.");
        return;
    }

    const forceRetrainLstm = Boolean(retrainEl?.checked);
    const forceRefreshResearch = Boolean(refreshEl?.checked);

    alertBox?.classList.add("d-none");
    if (btn) btn.disabled = true;

    try {
        const res = await apiRequest("/analysis/start", {
            method: "POST",
            body: JSON.stringify({
                company: activeProfile.company_name,
                company_name: activeProfile.company_name,
                ticker: activeProfile.ticker,
                forecast_horizon: forecastHorizon,
                model_config: confirmedLookbackWindow ? { lookback_window: confirmedLookbackWindow } : undefined,
                force_retrain_lstm: forceRetrainLstm,
                force_refresh_research: forceRefreshResearch,
            }),
        });
        setActiveAnalysisId(res.analysis_id);
        renderStatus(res.state);
        startPollingStatus();
        loadPreviousRuns();
    } catch (err) {
        showValidationError(err.message || "Failed to start Complete Analysis.");
        if (btn) btn.disabled = false;
    }
}

async function retryPipeline(pipeline) {
    if (!activeAnalysisId) return;
    try {
        const res = await apiRequest(`/analysis/retry/${encodeURIComponent(activeAnalysisId)}`, {
            method: "POST",
            body: JSON.stringify({ pipeline }),
        });
        renderStatus(res.state);
        startPollingStatus();
    } catch (err) {
        const alertBox = document.getElementById("analysisStartAlert");
        alertBox.className = "alert alert-danger mt-3 mb-0 small";
        alertBox.textContent = err.message;
        alertBox.classList.remove("d-none");
    }
}

function startPollingStatus() {
    stopPollingStatus();
    const polledId = activeAnalysisId;
    if (!polledId) return;

    const scheduleNext = (delayMs) => {
        analysisPollTimer = setTimeout(pollOnce, delayMs);
    };

    const pollOnce = async () => {
        if (!activeAnalysisId || activeAnalysisId !== polledId) {
            stopPollingStatus();
            return;
        }
        try {
            const st = await apiRequest(`/analysis/status/${encodeURIComponent(polledId)}`);
            pollConsecutiveErrors = 0;
            renderStatus(st);

            const isInProgress = st.overall_status === "running" || st.overall_status === "queued";
            if (!isInProgress) {
                stopPollingStatus();
                const startBtn = document.getElementById("startCompleteAnalysisBtn");
                if (startBtn) startBtn.disabled = false;
                loadPreviousRuns();
                return;
            }
            scheduleNext(POLL_INTERVAL_MS);
        } catch (err) {
            const status = err?.status;
            if (status === 404) {
                stopPollingStatus();
                setActiveAnalysisId(null);
                resetStatusDisplay();
                showAnalysisAlert("warning", `Analysis '${polledId}' was not found on the server.`);
                const startBtn = document.getElementById("startCompleteAnalysisBtn");
                if (startBtn) startBtn.disabled = false;
                loadPreviousRuns();
                return;
            }

            const isTransient = status === 502 || status === 503 || !status;
            pollConsecutiveErrors += 1;
            if (isTransient && pollConsecutiveErrors <= MAX_POLL_RETRIES) {
                const backoffMs = Math.min(15000, POLL_INTERVAL_MS * Math.pow(2, pollConsecutiveErrors - 1));
                showAnalysisAlert(
                    "warning",
                    `Temporary connection issue while checking analysis status (attempt ${pollConsecutiveErrors}/${MAX_POLL_RETRIES}). Retrying...`
                );
                scheduleNext(backoffMs);
                return;
            }

            stopPollingStatus();
            showAnalysisAlert(
                "danger",
                err?.message || "Stopped polling due to repeated server errors. Use Load or Refresh to check status."
            );
            const startBtn = document.getElementById("startCompleteAnalysisBtn");
            if (startBtn) startBtn.disabled = false;
        }
    };

    scheduleNext(POLL_INTERVAL_MS);
}

function renderStatus(st) {
    const p = st.pipelines || {};
    renderPipelineCard("lstm", p.lstm, "lstmPipeBadge", "lstmPipeBar", "lstmPipeTimes", "lstmPipeSteps", "lstmPipeError", "retryLstmBtn");
    renderPipelineCard("research", p.research, "researchPipeBadge", "researchPipeBar", "researchPipeTimes", "researchPipeSteps", "researchPipeError", "retryResearchBtn");
    renderPipelineCard("combined", p.combined, "combinedPipeBadge", "combinedPipeBar", "combinedPipeTimes", "combinedPipeSteps", "combinedPipeError", null);

    renderReportCards(st.analysis_id, st.reports || {}, p);
    updateWorkflowStepper(p);
    if (st.reports?.combined?.ready) {
        loadAndRenderHybridResults(st.analysis_id);
    } else {
        document.getElementById("hybridResultsSection")?.classList.add("d-none");
    }
}

let comparisonChartInstance = null;

function updateWorkflowStepper(pipes) {
    const lstm = pipes.lstm || {};
    const res = pipes.research || {};
    const comb = pipes.combined || {};
    const lstmSteps = lstm.steps || {};
    const combSteps = comb.steps || {};

    const setStep = (idx, state, label) => {
        const el = document.getElementById(`wfStep${idx}`);
        const txt = document.getElementById(`wfStep${idx}Text`);
        if (el) {
            el.classList.remove("is-running", "is-completed", "is-failed");
            if (state === "completed") el.classList.add("is-completed");
            else if (state === "running") el.classList.add("is-running");
            else if (state === "failed") el.classList.add("is-failed");
        }
        if (txt) txt.textContent = label;
    };

    const valSt = lstmSteps.dataset_validation === "completed" ? "completed" : lstm.status === "failed" ? "failed" : lstm.status === "running" ? "running" : "pending";
    setStep(1, valSt, valSt === "completed" ? "Validated" : valSt === "failed" ? "Failed" : valSt === "running" ? "Validating..." : "Pending");

    setStep(2, lstm.status, lstm.status === "completed" ? "Completed" : lstm.status === "failed" ? "Failed" : lstm.status === "running" ? `${lstm.progress_percent || 0}%` : "Pending");
    setStep(3, res.status, res.status === "completed" ? "Completed" : res.status === "failed" ? "Failed" : res.status === "running" ? `${res.progress_percent || 0}%` : "Pending");

    const hybSt = combSteps.hybrid_prediction || (comb.status === "failed" ? "failed" : "pending");
    setStep(4, hybSt, hybSt === "completed" ? "Completed" : hybSt === "failed" ? "Failed" : hybSt === "running" ? "Running..." : "Pending");

    const repSt = combSteps.final_report_generation || (comb.status === "failed" ? "failed" : "pending");
    setStep(5, repSt, repSt === "completed" ? "Ready" : repSt === "failed" ? "Failed" : repSt === "running" ? "Generating..." : "Pending");
}

let lastRenderedHybridId = null;

async function loadAndRenderHybridResults(analysisId) {
    if (lastRenderedHybridId === analysisId) return;
    try {
        const combined = await apiRequest(`/reports/${encodeURIComponent(analysisId)}/combined/json`);
        const hybrid = combined?.hybrid_prediction;
        if (!hybrid) return;
        lastRenderedHybridId = analysisId;

        const sec = document.getElementById("hybridResultsSection");
        sec?.classList.remove("d-none");

        const badge = document.getElementById("hybridCalibBadge");
        if (badge) {
            badge.textContent = hybrid.status_label || hybrid.hybrid_status || "Unavailable";
            badge.className = hybrid.is_calibrated ? "badge bg-success" : "badge bg-warning text-dark";
        }
        const inf = document.getElementById("hybridInfluenceText");
        if (inf) inf.textContent = hybrid.influence_explanation || "—";

        const setTxt = (id, val) => {
            const el = document.getElementById(id);
            if (el) el.textContent = val;
        };
        setTxt("hybLatestClose", hybrid.latest_historical_close != null ? `₹${Number(hybrid.latest_historical_close).toFixed(2)}` : "—");
        setTxt("hybLstmFinal", hybrid.final_lstm_price != null ? `₹${Number(hybrid.final_lstm_price).toFixed(2)}` : "—");
        setTxt("hybFinalPrice", hybrid.final_hybrid_price != null ? `₹${Number(hybrid.final_hybrid_price).toFixed(2)}` : "—");
        const pctEl = document.getElementById("hybExpectedPct");
        if (pctEl) {
            const pct = hybrid.final_expected_pct_change;
            pctEl.textContent = pct != null ? `${pct >= 0 ? "+" : ""}${pct}%` : "—";
            pctEl.className = `metric-value fs-5 ${pct > 0 ? "text-positive" : pct < 0 ? "text-negative" : ""}`;
        }
        setTxt("hybHorizonDisplay", hybrid.horizon_trading_days ? `${hybrid.horizon_trading_days} Trading Days` : "—");
        const rows = hybrid.forecasts || [];
        if (rows.length) {
            const last = rows[rows.length - 1];
            setTxt("hybUncertaintyDisplay", `₹${Number(last.lower_95).toFixed(2)} – ₹${Number(last.upper_95).toFixed(2)}`);
        }
        setTxt("hybFundamentalText", hybrid.fundamental_assessment || "—");
        setTxt("hybSentimentText", hybrid.market_sentiment || "—");
        setTxt("hybRiskText", hybrid.risk_assessment || "—");
        setTxt("hybridDisclaimer", hybrid.disclaimer || "");

        const cmpCtx = document.getElementById("analysisComparisonChart")?.getContext("2d");
        if (cmpCtx && rows.length && typeof Chart !== "undefined") {
            if (comparisonChartInstance) comparisonChartInstance.destroy();
            comparisonChartInstance = new Chart(cmpCtx, {
                type: "line",
                data: {
                    labels: rows.map((r) => r.date),
                    datasets: [
                        { label: "LSTM Forecast", data: rows.map((r) => r.lstm_predicted_price), borderColor: "#64748B", borderDash: [5, 4], borderWidth: 2, tension: 0.2 },
                        { label: "Hybrid Forecast", data: rows.map((r) => r.hybrid_predicted_price), borderColor: "#2563EB", borderWidth: 2.5, tension: 0.2 },
                        { label: "Upper 95%", data: rows.map((r) => r.upper_95), borderColor: "rgba(20, 184, 166, 0.35)", borderWidth: 1, pointRadius: 0, fill: false },
                        { label: "Lower 95%", data: rows.map((r) => r.lower_95), borderColor: "rgba(20, 184, 166, 0.35)", borderWidth: 1, pointRadius: 0, fill: "-1", backgroundColor: "rgba(20, 184, 166, 0.08)" },
                    ],
                },
                options: { responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false } },
            });
        }

        const sigGrid = document.getElementById("hybridSignalsGrid");
        const signals = (hybrid.structured_signals || {}).signals || {};
        if (sigGrid) {
            sigGrid.innerHTML = Object.entries(signals)
                .map(([key, item]) => {
                    const label = key.replace("_score", "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
                    const scoreStr = item.score != null ? `${item.score}/100` : "Unavailable";
                    const badgeCls = item.verified ? "bg-primary-subtle text-primary" : "bg-secondary-subtle text-secondary";
                    return `
                        <div class="col-6 col-md-3">
                            <div class="border rounded p-2 h-100 bg-light">
                                <div class="d-flex justify-content-between align-items-center mb-1">
                                    <span class="small fw-semibold text-truncate">${label}</span>
                                    <span class="badge ${badgeCls}">${scoreStr}</span>
                                </div>
                                <div class="text-muted" style="font-size: 0.72rem;">${item.evidence || "—"}</div>
                            </div>
                        </div>`;
                })
                .join("");
        }

        const tbody = document.getElementById("hybridForecastTableBody");
        if (tbody) {
            tbody.innerHTML = rows.length
                ? rows
                      .map(
                          (r) => `
                    <tr>
                        <td>T+${r.trading_day}</td>
                        <td>${r.date}</td>
                        <td>₹${Number(r.lstm_predicted_price).toFixed(2)}</td>
                        <td class="fw-semibold text-primary">₹${Number(r.hybrid_predicted_price).toFixed(2)}</td>
                        <td>${r.difference >= 0 ? "+" : ""}${Number(r.difference).toFixed(2)}</td>
                        <td>${r.expected_pct_change >= 0 ? "+" : ""}${r.expected_pct_change}%</td>
                        <td class="small text-muted">₹${Number(r.lower_95).toFixed(2)} – ₹${Number(r.upper_95).toFixed(2)}</td>
                    </tr>`
                      )
                      .join("")
                : '<tr><td colspan="7" class="text-center text-muted py-2">No hybrid forecast rows available.</td></tr>';
        }
    } catch (_) {
        // Ignore if combined report JSON is not yet readable
    }
}

function renderPipelineCard(key, pipe, badgeId, barId, timesId, stepsId, errId, retryBtnId) {
    if (!pipe) return;
    const badge = document.getElementById(badgeId);
    const bar = document.getElementById(barId);
    const times = document.getElementById(timesId);
    const stepsEl = document.getElementById(stepsId);
    const errEl = document.getElementById(errId);
    const retryBtn = retryBtnId ? document.getElementById(retryBtnId) : null;

    const status = pipe.status || "pending";
    const pct = pipe.progress_percent ?? 0;

    bar.style.width = `${pct}%`;
    bar.textContent = `${pct}%`;

    if (status === "completed") {
        badge.className = "badge badge-soft-success";
        badge.textContent = "Completed";
        bar.className = "progress-bar bg-success";
        errEl.classList.add("d-none");
        retryBtn?.classList.add("d-none");
    } else if (status === "running") {
        badge.className = "badge badge-soft-blue";
        badge.textContent = "Running";
        bar.className = "progress-bar progress-bar-striped progress-bar-animated bg-primary";
        errEl.classList.add("d-none");
        retryBtn?.classList.add("d-none");
    } else if (status === "failed") {
        badge.className = "badge badge-soft-danger";
        badge.textContent = "Failed";
        bar.className = "progress-bar bg-danger";
        errEl.textContent = pipe.error || "Pipeline failed.";
        errEl.classList.remove("d-none");
        retryBtn?.classList.remove("d-none");
    } else {
        badge.className = "badge bg-secondary-subtle text-secondary";
        badge.textContent = "Pending";
        bar.className = "progress-bar bg-secondary";
        errEl.classList.add("d-none");
        retryBtn?.classList.add("d-none");
    }

    times.textContent = `Start: ${formatTimestamp(pipe.started_at)} | End: ${formatTimestamp(pipe.completed_at)}`;

    const steps = pipe.steps || {};
    stepsEl.innerHTML = Object.entries(steps)
        .map(([k, v]) => {
            const label = STEP_LABELS[k] || k;
            const cls = v === "completed" ? "text-success fw-semibold" : v === "running" ? "text-primary fw-semibold" : "text-muted";
            const icon = v === "completed" ? "✓" : v === "running" ? "…" : "•";
            return `<li class="list-group-item d-flex justify-content-between px-0 py-1 ${cls}"><span>${icon} ${label}</span><span>${v}</span></li>`;
        })
        .join("");
}

function renderReportCards(analysisId, reports, pipes = {}) {
    const base = `${AppConfig.apiBase}/reports/${encodeURIComponent(analysisId)}`;
    const setCard = (info, pipe, badgeId, timeId, pdfId, jsonId) => {
        const badge = document.getElementById(badgeId);
        const timeEl = document.getElementById(timeId);
        const pdf = document.getElementById(pdfId);
        const json = document.getElementById(jsonId);
        if (timeEl) timeEl.textContent = pipe?.completed_at ? formatTimestamp(pipe.completed_at) : "—";

        if (info?.ready) {
            badge.className = "badge badge-soft-success";
            badge.textContent = "Ready";
            pdf.href = `${base}/${pdfId.replace("dl", "").replace("Pdf", "").toLowerCase()}/pdf`;
            json.href = `${base}/${jsonId.replace("dl", "").replace("Json", "").toLowerCase()}/json`;
            pdf.classList.remove("disabled");
            json.classList.remove("disabled");
        } else if (pipe?.status === "failed") {
            badge.className = "badge badge-soft-danger";
            badge.textContent = "Failed";
            pdf.href = "#";
            json.href = "#";
            pdf.classList.add("disabled");
            json.classList.add("disabled");
        } else if (pipe?.status === "running") {
            badge.className = "badge badge-soft-blue";
            badge.textContent = "Processing";
            pdf.href = "#";
            json.href = "#";
            pdf.classList.add("disabled");
            json.classList.add("disabled");
        } else {
            badge.className = "badge bg-secondary-subtle text-secondary";
            badge.textContent = "Not Ready";
            pdf.href = "#";
            json.href = "#";
            pdf.classList.add("disabled");
            json.classList.add("disabled");
        }
    };

    setCard(reports.lstm, pipes.lstm, "repLstmBadge", "repLstmTime", "dlLstmPdf", "dlLstmJson");
    setCard(reports.research, pipes.research, "repResearchBadge", "repResearchTime", "dlResearchPdf", "dlResearchJson");
    setCard(reports.combined, pipes.combined, "repCombinedBadge", "repCombinedTime", "dlCombinedPdf", "dlCombinedJson");
}

async function loadPreviousRuns() {
    const tbody = document.getElementById("previousRunsBody");
    try {
        const res = await apiRequest("/analysis/list");
        const runs = res.analyses || [];
        if (!runs.length) {
            tbody.innerHTML = '<tr><td colspan="6" class="text-center text-muted py-3">No analysis runs yet.</td></tr>';
            return;
        }
        tbody.innerHTML = runs
            .map(
                (r) => `
                <tr>
                    <td class="fw-semibold">${r.analysis_id}</td>
                    <td>${r.dataset_filename || "—"}</td>
                    <td>${r.forecast_horizon}d</td>
                    <td>${r.overall_status}</td>
                    <td>${formatTimestamp(r.created_at)}</td>
                    <td class="text-end">
                        <div class="d-inline-flex gap-1">
                            <button type="button" class="btn btn-outline-primary btn-sm" onclick="selectRun('${r.analysis_id}')">Load</button>
                            <button type="button" class="btn btn-outline-danger btn-sm" onclick="deleteRun('${r.analysis_id}')">Delete</button>
                        </div>
                    </td>
                </tr>
            `
            )
            .join("");
    } catch {
        tbody.innerHTML = '<tr><td colspan="6" class="text-center text-muted py-3">Unable to load runs.</td></tr>';
    }
}

window.selectRun = async function (analysisId) {
    stopPollingStatus();
    setActiveAnalysisId(analysisId);
    try {
        const st = await apiRequest(`/analysis/status/${encodeURIComponent(analysisId)}`);
        renderStatus(st);
        if (st.overall_status === "running" || st.overall_status === "queued") {
            startPollingStatus();
        }
    } catch (err) {
        if (err?.status === 404) {
            setActiveAnalysisId(null);
            resetStatusDisplay();
            showAnalysisAlert("warning", `Analysis '${analysisId}' was not found on the server.`);
        } else {
            showAnalysisAlert("danger", err?.message || "Failed to load analysis status.");
        }
    }
};

window.deleteRun = async function (analysisId) {
    if (!confirm(`Delete analysis run '${analysisId}' and its generated reports?`)) {
        return;
    }
    try {
        await apiRequest(`/analysis/${encodeURIComponent(analysisId)}`, { method: "DELETE" });
        if (activeAnalysisId === analysisId) {
            stopPollingStatus();
            setActiveAnalysisId(null);
            lastRenderedHybridId = null;
            document.getElementById("hybridResultsSection")?.classList.add("d-none");
            renderReportCards(analysisId, {});
        }
        await loadPreviousRuns();
    } catch (err) {
        alert(err.message || "Failed to delete analysis run.");
    }
};
