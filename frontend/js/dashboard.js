/**
 * Dashboard visualizations & Dataset Explorer logic (index.html & dataset.html).
 */

let mainUnifiedChartInstance = null;
let cachedChartData = null;
let cachedHybridData = null;
let selectedRangeDays = "all";
let volumeChartInstance = null;
let qualityChartInstance = null;
let hybridForecastChartInstance = null;
let techIndicatorChartInstance = null;

let previewOffset = 0;
const previewLimit = 50;

document.addEventListener("DOMContentLoaded", () => {
    const page = document.body.getAttribute("data-page");
    if (page === "dashboard") {
        document.querySelectorAll(".range-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                document.querySelectorAll(".range-btn").forEach((b) => b.classList.remove("active"));
                btn.classList.add("active");
                selectedRangeDays = btn.dataset.range || "all";
                renderMainUnifiedChart();
            });
        });
        loadDashboard();
    } else if (page === "dataset") {
        initDatasetExplorer();
    }
});

async function loadDashboard() {
    const emptyState = document.getElementById("dashboardEmptyState");
    const content = document.getElementById("dashboardContent");
    const mappingWarning = document.getElementById("mappingPendingBanner");

    try {
        const data = await apiRequest("/dataset/summary");
        if (!data.has_dataset) {
            emptyState?.classList.remove("d-none");
            content?.classList.add("d-none");
            return;
        }

        emptyState?.classList.add("d-none");
        content?.classList.remove("d-none");

        const compName = data.company_name || data.company || "Company";
        const compTicker = data.ticker || data.symbol || "";
        const sel = document.getElementById("companySelector");
        if (sel && compName) {
            const val = `${compName}|${compTicker}`;
            if (![...sel.options].some((o) => o.value === val)) {
                const opt = document.createElement("option");
                opt.value = val;
                opt.textContent = compTicker ? `${compName} (${compTicker})` : compName;
                sel.appendChild(opt);
            }
            sel.value = val;
        }
        const chartTitle = document.getElementById("closePriceChartTitle");
        if (chartTitle) {
            chartTitle.textContent = compTicker
                ? `Historical Price, LSTM & Hybrid Forecast (${compName} - ${compTicker})`
                : `Historical Price, LSTM & Hybrid Forecast (${compName})`;
        }
        const heroComp = document.getElementById("heroCompanyText");
        const heroDs = document.getElementById("heroDatasetStatus");
        if (heroComp) heroComp.textContent = compTicker ? `${compName} (${compTicker})` : compName;
        if (heroDs) heroDs.textContent = `${data.original_filename || "Dataset"} (${data.status || "uploaded"})`;
        const heroCardDs = document.getElementById("heroCardDatasetStatus");
        if (heroCardDs) {
            heroCardDs.textContent = data.status ? data.status.replace(/_/g, " ").toUpperCase() : "UPLOADED";
            heroCardDs.className = data.status === "preprocessed" ? "badge badge-soft-success" : "badge badge-soft-blue";
        }

        populateUploadMeta(data);

        if (data.status === "awaiting_mapping" || !data.summary) {
            mappingWarning?.classList.remove("d-none");
            return;
        }

        mappingWarning?.classList.add("d-none");
        populateOverviewCards(data.summary.overview);
        populatePriceCards(data.summary.price_statistics);
        populateQualityPanel(data.post_validation_report || data.validation_report);

        const valRep = data.post_validation_report || data.validation_report;
        if (valRep) {
            const c = valRep.checks || {};
            const ohlc = c.ohlc_consistency || {};
            const total = Math.max(1, valRep.total_rows || 1);
            const bad = (c.invalid_dates || 0) + (c.exact_duplicates || 0) + (ohlc.total_violating_rows || 0) + (c.total_missing_values || 0);
            const qScore = Math.max(0, Math.min(100, Math.round(((total - Math.min(total, bad)) / total) * 100)));
            const qEl = document.getElementById("dashQualityScore");
            if (qEl) qEl.textContent = `${qScore}/100`;
        }
        const recSub = document.getElementById("statTotalRecordsSub");
        if (recSub) recSub.textContent = `${formatInteger(data.summary.overview.total_records)} records`;

        const chartData = await apiRequest("/dataset/chart-data");
        cachedChartData = chartData;
        renderStockCharts(chartData);
        renderMainUnifiedChart();
        await loadUnifiedDashboardWidgets(data);
    } catch (err) {
        console.error("Failed to load dashboard:", err);
    }
}

function populateUploadMeta(data) {
    const setText = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    };
    const statusEl = document.getElementById("datasetStatusBadge");
    if (statusEl) statusEl.innerHTML = statusBadgeHtml(data.status);

    setText("recentFileName", data.original_filename || "—");
    setText("recentFileSize", formatBytes(data.file_size_bytes));
    setText("recentUploadedAt", formatTimestamp(data.uploaded_at));
    setText("recentProcessedAt", data.processed_at ? formatTimestamp(data.processed_at) : "Not yet preprocessed");
    setText("recentDataSource", data.source === "processed" ? "Cleaned Dataset" : "Original Uploaded Dataset");
}

function populateOverviewCards(overview) {
    if (!overview) return;
    document.getElementById("statTotalRecords").textContent = formatInteger(overview.total_records);
    document.getElementById("statStartDate").textContent = overview.start_date || "—";
    document.getElementById("statEndDate").textContent = overview.end_date || "—";
    document.getElementById("statTradingDays").textContent = formatInteger(overview.total_trading_days);
    document.getElementById("statColumns").textContent = formatInteger(overview.number_of_columns);
    document.getElementById("statMissingValues").textContent = formatInteger(overview.missing_values);
    document.getElementById("statDuplicates").textContent = formatInteger(overview.duplicate_records);
}

function populatePriceCards(stats) {
    if (!stats) return;
    document.getElementById("statHighestClose").textContent = formatCurrencyINR(stats.highest_close);
    document.getElementById("statLowestClose").textContent = formatCurrencyINR(stats.lowest_close);
    document.getElementById("statAvgClose").textContent = formatCurrencyINR(stats.average_close);
    document.getElementById("statLatestClose").textContent = formatCurrencyINR(stats.latest_close);
    document.getElementById("statAvgVolume").textContent = formatInteger(Math.round(stats.average_volume || 0));
}

function populateQualityPanel(val) {
    const listEl = document.getElementById("qualitySummaryList");
    const badgeEl = document.getElementById("qualityStatusBadge");
    if (!listEl || !val) return;

    if (badgeEl) {
        if (val.status === "passed") {
            badgeEl.className = "badge badge-soft-success";
            badgeEl.textContent = "Clean";
        } else if (val.status === "passed_with_warnings") {
            badgeEl.className = "badge badge-soft-warning";
            badgeEl.textContent = "Warnings";
        } else {
            badgeEl.className = "badge badge-soft-danger";
            badgeEl.textContent = "Issues Found";
        }
    }

    const c = val.checks || {};
    const ohlc = c.ohlc_consistency || {};
    const items = [
        { label: "Invalid Dates", value: c.invalid_dates ?? 0 },
        { label: "Missing Values", value: c.total_missing_values ?? 0 },
        { label: "Exact Duplicates", value: c.exact_duplicates ?? 0 },
        { label: "OHLC Consistency Violations", value: ohlc.total_violating_rows ?? 0 },
        { label: "Negative Volume Rows", value: c.negative_volume ?? 0 },
    ];

    listEl.innerHTML = items
        .map(
            (item) => `
            <li class="list-group-item d-flex justify-content-between align-items-center px-0">
                <span class="small text-secondary">${item.label}</span>
                <span class="fw-semibold tabular-nums ${item.value > 0 ? "text-warning" : "text-success"}">${formatInteger(item.value)}</span>
            </li>
        `
        )
        .join("");
}

function renderStockCharts(chart) {
    const labels = chart.labels || [];

    // Trading Volume Bar Chart
    const volCtx = document.getElementById("volumeChart")?.getContext("2d");
    if (volCtx) {
        if (volumeChartInstance) volumeChartInstance.destroy();
        volumeChartInstance = new Chart(volCtx, {
            type: "bar",
            data: {
                labels,
                datasets: [
                    {
                        label: "Trading Volume",
                        data: chart.volume || [],
                        backgroundColor: "rgba(17, 34, 64, 0.78)",
                        borderRadius: 2,
                    },
                ],
            },
            options: baseChartOptions("Shares Traded"),
        });
    }
}

function renderQualityChart(val, overview) {
    const ctx = document.getElementById("qualitySummaryChart")?.getContext("2d");
    if (!ctx || !val || !overview) return;

    const c = val.checks || {};
    const ohlc = c.ohlc_consistency || {};
    const totalRows = overview.total_records || 0;
    const issueRows = Math.min(
        totalRows,
        (c.invalid_dates || 0) + (c.exact_duplicates || 0) + (ohlc.total_violating_rows || 0)
    );
    const cleanRows = Math.max(0, totalRows - issueRows);

    if (qualityChartInstance) qualityChartInstance.destroy();
    qualityChartInstance = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: ["Clean Records", "Invalid Dates", "Duplicates", "OHLC Violations"],
            datasets: [
                {
                    data: [
                        cleanRows,
                        c.invalid_dates || 0,
                        c.exact_duplicates || 0,
                        ohlc.total_violating_rows || 0,
                    ],
                    backgroundColor: ["#0f766e", "#f59e0b", "#3b82f6", "#b91c1c"],
                    borderWidth: 1,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } },
            },
        },
    });
}

function baseChartOptions(yTitle) {
    return {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
            legend: { position: "top", labels: { boxWidth: 12, font: { size: 12 } } },
        },
        scales: {
            x: {
                ticks: { maxTicksLimit: 10, font: { size: 11 } },
                grid: { display: false },
            },
            y: {
                title: { display: true, text: yTitle, font: { size: 11 } },
                ticks: { font: { size: 11 } },
                grid: { color: "rgba(15, 23, 42, 0.06)" },
            },
        },
    };
}

/* ==================== Dataset Explorer (dataset.html) ==================== */

async function initDatasetExplorer() {
    const emptyState = document.getElementById("explorerEmptyState");
    const content = document.getElementById("explorerContent");

    document.getElementById("previewSourceSelect")?.addEventListener("change", () => {
        previewOffset = 0;
        loadPreviewTable();
    });
    document.getElementById("prevPageBtn")?.addEventListener("click", () => {
        if (previewOffset >= previewLimit) {
            previewOffset -= previewLimit;
            loadPreviewTable();
        }
    });
    document.getElementById("nextPageBtn")?.addEventListener("click", () => {
        previewOffset += previewLimit;
        loadPreviewTable();
    });

    try {
        const summary = await apiRequest("/dataset/summary");
        if (!summary.has_dataset) {
            emptyState?.classList.remove("d-none");
            content?.classList.add("d-none");
            return;
        }
        emptyState?.classList.add("d-none");
        content?.classList.remove("d-none");

        renderExplorerDetails(summary);
        await loadPreviewTable();
    } catch (err) {
        console.error("Failed to initialize dataset explorer:", err);
        if (emptyState) {
            emptyState.classList.remove("d-none");
            const desc = emptyState.querySelector("p");
            if (desc) {
                desc.textContent = err?.message || "Unable to load dataset summary. Please verify the backend API is running.";
            }
        }
        content?.classList.add("d-none");
    }
}

function renderExplorerDetails(summary) {
    const valBox = document.getElementById("explorerValidationDetails");
    const prepBox = document.getElementById("explorerPreprocessingDetails");
    const val = summary.validation_report;
    const prep = summary.preprocessing_report;
    const overview = (summary.summary || {}).overview || {};

    const setExp = (id, text) => {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    };
    if (val) {
        const c = val.checks || {};
        const ohlc = c.ohlc_consistency || {};
        const total = Math.max(1, val.total_rows || 1);
        const bad = (c.invalid_dates || 0) + (c.exact_duplicates || 0) + (ohlc.total_violating_rows || 0) + (c.total_missing_values || 0);
        const qScore = Math.max(0, Math.min(100, Math.round(((total - Math.min(total, bad)) / total) * 100)));
        setExp("expQualityScore", `${qScore}/100`);
        setExp("expMissingDup", `${c.total_missing_values ?? 0} / ${c.exact_duplicates ?? 0}`);
        setExp("expOutlierCount", `${(ohlc.total_violating_rows || 0) + (c.negative_volume || 0) + (c.non_positive_prices || 0)}`);
        renderQualityChart(val, overview);
    }
    setExp("expRowColCount", `${formatInteger(overview.total_records || 0)} / ${overview.num_columns || 6}`);
    setExp("expDateRange", overview.start_date && overview.end_date ? `${overview.start_date} → ${overview.end_date}` : "—");
    const usableCount = overview.total_records || 0;
    setExp("expIndicatorStatus", usableCount >= 150 ? "Full (incl. SMA 50)" : usableCount >= 40 ? "Short-Window (SMA 20)" : "Insufficient Rows");

    const colBody = document.getElementById("explorerColumnAnalysis");
    if (colBody && val) {
        const missingCols = (val.checks || {}).missing_by_column || {};
        const mapping = summary.column_mapping || {};
        const cols = Object.keys(mapping).length ? Object.keys(mapping) : ["Date", "Open", "High", "Low", "Close", "Volume"];
        colBody.innerHTML = cols
            .map((col) => {
                const dtype = col === "Date" ? "datetime64" : col === "Volume" ? "int64 / float64" : "float64";
                const miss = missingCols[col] ?? 0;
                return `<tr><td class="fw-semibold">${col}</td><td class="text-muted">${dtype}</td><td>${miss}</td></tr>`;
            })
            .join("");
    }

    const dlBtn = document.getElementById("downloadCleanedCsvBtn");
    if (dlBtn) {
        dlBtn.href = `${AppConfig.apiBase}/dataset/download`;
        if (summary.status === "preprocessed" || summary.status === "processed") {
            dlBtn.classList.remove("disabled");
        } else {
            dlBtn.classList.add("disabled");
        }
    }

    if (valBox && val) {
        const c = val.checks || {};
        const ohlc = c.ohlc_consistency || {};
        valBox.innerHTML = `
            <div class="row g-3 small">
                <div class="col-md-3"><strong>Status:</strong> ${val.status}</div>
                <div class="col-md-3"><strong>Total Rows:</strong> ${formatInteger(val.total_rows)}</div>
                <div class="col-md-3"><strong>Invalid Dates:</strong> ${formatInteger(c.invalid_dates ?? 0)}</div>
                <div class="col-md-3"><strong>Exact Duplicates:</strong> ${formatInteger(c.exact_duplicates ?? 0)}</div>
                <div class="col-md-3"><strong>Missing Values:</strong> ${formatInteger(c.total_missing_values ?? 0)}</div>
                <div class="col-md-3"><strong>Negative Volume:</strong> ${formatInteger(c.negative_volume ?? 0)}</div>
                <div class="col-md-6"><strong>OHLC Violations:</strong> ${formatInteger(ohlc.total_violating_rows ?? 0)} (High&lt;Open: ${ohlc.high_lt_open ?? 0}, High&lt;Close: ${ohlc.high_lt_close ?? 0}, Low&gt;Open: ${ohlc.low_gt_open ?? 0}, Low&gt;Close: ${ohlc.low_gt_close ?? 0})</div>
            </div>
        `;
    }

    if (prepBox) {
        if (!prep) {
            prepBox.innerHTML = '<p class="text-muted small mb-0">Dataset has not been preprocessed yet. Go to <a href="upload.html">Upload &amp; Process</a> to run preprocessing.</p>';
        } else {
            prepBox.innerHTML = `
                <div class="row g-3 small">
                    <div class="col-md-3"><strong>Missing Strategy:</strong> ${prep.missing_method}</div>
                    <div class="col-md-3"><strong>Initial &rarr; Final Rows:</strong> ${formatInteger(prep.initial_rows)} &rarr; ${formatInteger(prep.final_rows)}</div>
                    <div class="col-md-3"><strong>Duplicates Removed:</strong> ${formatInteger(prep.duplicates_removed)}</div>
                    <div class="col-md-3"><strong>Normalization Applied:</strong> ${prep.normalization_applied ? "Yes" : "No (Deferred to Step 2)"}</div>
                </div>
            `;
        }
    }
}

async function loadUnifiedDashboardWidgets(summaryData) {
    const setTxt = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    };

    const profile = summaryData.company_profile || {};
    const compName = profile.company_name || summaryData.company_name || summaryData.company || "Not Selected";
    const ticker = profile.ticker || summaryData.ticker || "—";
    const exchange = profile.exchange || "—";
    setTxt("dashCompanyName", compName);
    setTxt("dashTickerExchange", `${ticker} | ${exchange}`);

    const latestClose = ((summaryData.summary || {}).price_statistics || {}).latest_close;
    setTxt("dashLatestClose", latestClose != null ? `₹${Number(latestClose).toFixed(2)}` : "—");
    setTxt("heroCardLatestClose", latestClose != null ? `₹${Number(latestClose).toFixed(2)}` : "—");

    try {
        const listRes = await apiRequest("/analysis/list");
        const runs = listRes.analyses || [];
        const tbody = document.getElementById("dashRecentHistoryBody");
        if (tbody) {
            tbody.innerHTML = runs.length
                ? runs.slice(0, 6).map((r) => {
                    const p = r.pipelines || {};
                    const repCount = ["lstm", "research", "combined"].filter((k) => (r.reports || {})[k]?.ready).length;
                    return `
                    <tr>
                        <td class="fw-semibold">${r.company_name || r.company || "—"} <span class="text-muted">(${r.ticker || "—"})</span></td>
                        <td>${r.dataset_filename || "—"}</td>
                        <td>${formatTimestamp(r.created_at)}</td>
                        <td><span class="badge ${(p.lstm || {}).status === "completed" ? "badge-soft-success" : "bg-secondary"}">${(p.lstm || {}).status || "—"}</span></td>
                        <td><span class="badge ${(p.research || {}).status === "completed" ? "badge-soft-success" : "bg-secondary"}">${(p.research || {}).status || "—"}</span></td>
                        <td><span class="badge ${r.overall_status === "completed" ? "badge-soft-success" : "bg-secondary"}">${r.overall_status || "—"}</span></td>
                        <td class="text-end"><a href="analysis.html" class="btn btn-outline-primary btn-sm py-0 px-2">${repCount}/3 Reports</a></td>
                    </tr>`;
                }).join("")
                : '<tr><td colspan="7" class="text-center text-muted py-3">No completed analyses yet.</td></tr>';
        }

        const latestRun = runs.find((r) => !summaryData.dataset_id || r.dataset_id === summaryData.dataset_id) || runs[0];
        if (latestRun) {
            setTxt("heroLastAnalysis", formatTimestamp(latestRun.created_at));
            setTxt("dashLastAnalysisDate", `Last analysis: ${formatTimestamp(latestRun.created_at)}`);
            setTxt("dashForecastHorizon", `Horizon: ${latestRun.forecast_horizon || "—"} trading days`);
            const stRes = await apiRequest(`/analysis/status/${encodeURIComponent(latestRun.analysis_id)}`);
            const pipes = stRes.pipelines || {};
            const setBadge = (id, st) => {
                const el = document.getElementById(id);
                if (!el) return;
                el.textContent = st || "pending";
                el.className = st === "completed" ? "badge badge-soft-success" : st === "failed" ? "badge badge-soft-danger" : "badge bg-secondary";
            };
            setBadge("dashLstmStatus", (pipes.lstm || {}).status);
            setBadge("dashGeminiStatus", (pipes.research || {}).status);
            setBadge("dashOverallStatus", stRes.overall_status);

            if (stRes.reports?.combined?.ready) {
                const combined = await apiRequest(`/reports/${encodeURIComponent(latestRun.analysis_id)}/combined/json`);
                const hybrid = combined.hybrid_prediction || {};
                cachedHybridData = hybrid;
                setBadge("dashHybridStatus", hybrid.hybrid_status || "unavailable");
                setTxt("dashLstmPrice", hybrid.final_lstm_price != null ? `₹${Number(hybrid.final_lstm_price).toFixed(2)}` : "—");
                setTxt("dashHybridPrice", hybrid.final_hybrid_price != null ? `₹${Number(hybrid.final_hybrid_price).toFixed(2)}` : "—");
                setTxt("heroCardHybridForecast", hybrid.final_hybrid_price != null ? `₹${Number(hybrid.final_hybrid_price).toFixed(2)}` : "—");
                setTxt("dashHybridCalibSub", hybrid.is_calibrated ? "Walk-forward calibrated" : "Experimental");
                const chgEl = document.getElementById("dashExpectedChange");
                if (chgEl) {
                    const pct = hybrid.final_expected_pct_change;
                    chgEl.textContent = pct != null ? `${pct >= 0 ? "+" : ""}${pct}%` : "—";
                    chgEl.className = `metric-value ${pct > 0 ? "text-positive" : pct < 0 ? "text-negative" : ""}`;
                }
                renderMainUnifiedChart();
                renderDashboardFinancialSummary(combined);
            }
        }
    } catch (_) {
        // Non-blocking if no analysis runs exist yet
    }

    try {
        const evalRes = await apiRequest("/model/evaluation");
        const m = evalRes.metrics || {};
        setTxt("dashMetricMae", m.mae != null ? `₹${m.mae}` : "—");
        setTxt("dashMetricRmse", m.rmse != null ? `₹${m.rmse}` : "—");
        setTxt("dashMetricMape", m.mape != null ? `${m.mape}%` : "—");
        setTxt("dashMetricR2", m.r2 != null ? `${m.r2}` : "—");
    } catch (_) {
        // Model may not be trained yet
    }
}

function renderMainUnifiedChart() {
    const ctx = document.getElementById("mainUnifiedChart")?.getContext("2d");
    if (!ctx || !cachedChartData) return;

    let labels = cachedChartData.labels || [];
    let closes = cachedChartData.close || [];
    if (selectedRangeDays !== "all") {
        const n = parseInt(selectedRangeDays, 10);
        if (!Number.isNaN(n) && labels.length > n) {
            labels = labels.slice(-n);
            closes = closes.slice(-n);
        }
    }

    const hybRows = (cachedHybridData && cachedHybridData.forecasts) || [];
    const forecastLabels = hybRows.map((r) => r.date);
    const allLabels = labels.concat(forecastLabels);
    const histSeries = closes.concat(new Array(forecastLabels.length).fill(null));
    const padNulls = new Array(Math.max(0, labels.length - 1)).fill(null);
    const lastHist = closes.length ? closes[closes.length - 1] : null;
    const lstmSeries = hybRows.length ? padNulls.concat([lastHist], hybRows.map((r) => r.lstm_predicted_price)) : [];
    const hybridSeries = hybRows.length ? padNulls.concat([lastHist], hybRows.map((r) => r.hybrid_predicted_price)) : [];

    const datasets = [
        {
            label: "Historical Close (₹)",
            data: histSeries,
            borderColor: "#0B1220",
            backgroundColor: "rgba(37, 99, 235, 0.06)",
            borderWidth: 2,
            pointRadius: labels.length > 150 ? 0 : 1.5,
            fill: true,
            tension: 0.15,
        },
    ];
    if (lstmSeries.length) {
        datasets.push({
            label: "LSTM Forecast (₹)",
            data: lstmSeries,
            borderColor: "#64748B",
            borderDash: [5, 4],
            borderWidth: 2,
            pointRadius: 2.5,
            tension: 0.15,
        });
    }
    if (hybridSeries.length) {
        datasets.push({
            label: "Hybrid Final Forecast (₹)",
            data: hybridSeries,
            borderColor: "#2563EB",
            borderWidth: 2.5,
            pointRadius: 3,
            tension: 0.15,
        });
    }

    if (mainUnifiedChartInstance) mainUnifiedChartInstance.destroy();
    mainUnifiedChartInstance = new Chart(ctx, {
        type: "line",
        data: { labels: allLabels, datasets },
        options: baseChartOptions("Price (₹)"),
    });
}

function renderHybridDashboardChart(hybrid) {
    const ctx = document.getElementById("hybridForecastChart")?.getContext("2d");
    const rows = hybrid.forecasts || [];
    const note = document.getElementById("hybridForecastNote");
    if (note) note.textContent = hybrid.influence_explanation || hybrid.status_label || "";
    if (!ctx || !rows.length) return;

    if (hybridForecastChartInstance) hybridForecastChartInstance.destroy();
    hybridForecastChartInstance = new Chart(ctx, {
        type: "line",
        data: {
            labels: rows.map((r) => r.date),
            datasets: [
                { label: "LSTM Forecast", data: rows.map((r) => r.lstm_predicted_price), borderColor: "#64748b", borderDash: [5, 4], borderWidth: 2, tension: 0.2 },
                { label: "Hybrid Final Forecast", data: rows.map((r) => r.hybrid_predicted_price), borderColor: "#2563eb", borderWidth: 2.5, tension: 0.2 },
            ],
        },
        options: baseChartOptions("Price (₹)"),
    });
}

function renderDashboardTechChart(tail) {
    const ctx = document.getElementById("techIndicatorChart")?.getContext("2d");
    const badge = document.getElementById("dashTechTrendBadge");
    if (badge) {
        badge.textContent = "Indicators Ready";
        badge.className = "badge badge-soft-success";
    }
    if (!ctx) return;

    if (techIndicatorChartInstance) techIndicatorChartInstance.destroy();
    const datasets = [
        { label: "Close", data: tail.close || [], borderColor: "#0b192c", borderWidth: 2, pointRadius: 0 },
        { label: "SMA 20", data: tail.sma_20 || [], borderColor: "#2563eb", borderWidth: 1.5, pointRadius: 0 },
    ];
    if ((tail.sma_50 || []).some((v) => v != null)) {
        datasets.push({ label: "SMA 50", data: tail.sma_50, borderColor: "#0f766e", borderWidth: 1.5, pointRadius: 0 });
    }
    techIndicatorChartInstance = new Chart(ctx, {
        type: "line",
        data: { labels: tail.dates || [], datasets },
        options: baseChartOptions("Price (₹)"),
    });
}

function renderDashboardFinancialSummary(combined) {
    const box = document.getElementById("dashFinancialSummary");
    if (!box) return;
    const fin = combined.financial_analysis || {};
    const sigs = ((combined.structured_signals || {}).signals) || {};
    const fundScore = (sigs.fundamental_strength_score || {}).score;
    const sentScore = (sigs.market_sentiment_score || {}).score;
    const riskScore = (sigs.risk_score || {}).score;
    box.innerHTML = `
        <div class="small">
            <div class="mb-2"><strong>Reporting Period:</strong> ${fin.reporting_period || "—"}</div>
            <div class="mb-2"><strong>Revenue:</strong> ${fin.revenue || "Unavailable"} | <strong>Net Profit:</strong> ${fin.net_profit_or_loss || "Unavailable"}</div>
            <div class="mb-2"><strong>EBITDA:</strong> ${fin.ebitda || "Unavailable"}</div>
            <div class="d-flex flex-wrap gap-2 mt-2">
                <span class="badge bg-primary-subtle text-primary">Fundamental: ${fundScore != null ? fundScore + "/100" : "N/A"}</span>
                <span class="badge bg-info-subtle text-dark">Sentiment: ${sentScore != null ? sentScore + "/100" : "N/A"}</span>
                <span class="badge bg-warning-subtle text-dark">Risk: ${riskScore != null ? riskScore + "/100" : "N/A"}</span>
            </div>
        </div>
    `;
}

async function loadPreviewTable() {
    const source = document.getElementById("previewSourceSelect")?.value || "auto";
    const thead = document.getElementById("previewTableHead");
    const tbody = document.getElementById("previewTableBody");
    const info = document.getElementById("previewPaginationInfo");
    const prevBtn = document.getElementById("prevPageBtn");
    const nextBtn = document.getElementById("nextPageBtn");

    try {
        const res = await apiRequest(`/dataset/preview?source=${encodeURIComponent(source)}&limit=${previewLimit}&offset=${previewOffset}`);
        const cols = res.columns || [];
        const rows = res.rows || [];

        thead.innerHTML = `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
        if (rows.length === 0) {
            tbody.innerHTML = `<tr><td colspan="${cols.length}" class="text-center text-muted py-4">No rows available.</td></tr>`;
        } else {
            tbody.innerHTML = rows
                .map(
                    (row) =>
                        `<tr>${cols
                            .map((c) => `<td>${row[c] === null || row[c] === undefined ? '<span class="text-muted">NULL</span>' : row[c]}</td>`)
                            .join("")}</tr>`
                )
                .join("");
        }

        const start = res.total_rows === 0 ? 0 : res.offset + 1;
        const end = Math.min(res.offset + rows.length, res.total_rows);
        info.textContent = `Showing ${start}–${end} of ${formatInteger(res.total_rows)} rows (${res.source})`;

        prevBtn.disabled = res.offset <= 0;
        nextBtn.disabled = res.offset + rows.length >= res.total_rows;
    } catch (err) {
        tbody.innerHTML = `<tr><td class="text-danger">${err.message}</td></tr>`;
    }
}
