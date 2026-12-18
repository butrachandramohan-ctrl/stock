/**
 * LSTM Prediction Dashboard logic (predictions.html).
 */

let lossChart = null;
let actualVsPredChart = null;
let futureForecastChart = null;
let errorChart = null;
let featureImpChart = null;
let indicatorsChart = null;
let rsiChart = null;
let trainingPollTimer = null;

document.addEventListener("DOMContentLoaded", () => {
    initPredictionPage();
});

async function initPredictionPage() {
    document.getElementById("startTrainBtn")?.addEventListener("click", startTraining);
    document.getElementById("generateForecastBtn")?.addEventListener("click", generateForecast);
    document.getElementById("cfgLookback")?.addEventListener("change", checkLookbackFeasibility);
    document.querySelectorAll(".lb-preset").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.getElementById("cfgLookback").value = btn.getAttribute("data-lb");
            checkLookbackFeasibility();
        });
    });

    try {
        const cfgRes = await apiRequest("/model/config");
        if (!cfgRes.active_dataset_available) {
            document.getElementById("predEmptyState")?.classList.remove("d-none");
            document.getElementById("predContent")?.classList.add("d-none");
            document.getElementById("modelArtifactBadge").textContent = "No Preprocessed Dataset";
            return;
        }

        document.getElementById("predEmptyState")?.classList.add("d-none");
        document.getElementById("predContent")?.classList.remove("d-none");

        if (cfgRes.company_name) {
            const label = cfgRes.ticker ? `${cfgRes.company_name} (${cfgRes.ticker})` : cfgRes.company_name;
            const titleEl = document.getElementById("predCompanyTitle");
            if (titleEl) titleEl.textContent = `${label} — LSTM Prediction Engine`;
        }

        // Populate defaults
        const d = cfgRes.defaults;
        document.getElementById("cfgLookback").value = String(cfgRes.lookback_window || d.lookback_window || 60);
        document.getElementById("cfgEpochs").value = d.epochs;
        document.getElementById("cfgBatchSize").value = d.batch_size;
        document.getElementById("cfgLearningRate").value = d.learning_rate;
        if (document.getElementById("cfgLoss")) document.getElementById("cfgLoss").value = d.loss || "huber";
        document.getElementById("cfgHorizon").value = d.forecast_horizon;

        renderFeasibilityBanner(cfgRes.dataset_feasibility);
        await refreshTrainingStatusAndResults();
    } catch (err) {
        console.error("Failed to initialize prediction dashboard:", err);
    }
}

async function checkLookbackFeasibility() {
    const lb = Number(document.getElementById("cfgLookback")?.value || 60);
    try {
        const cfgRes = await apiRequest(`/model/config?lookback_window=${encodeURIComponent(lb)}`);
        renderFeasibilityBanner(cfgRes.dataset_feasibility);
    } catch {
        // Ignore transient check errors
    }
}

function renderFeasibilityBanner(f) {
    const box = document.getElementById("datasetFeasibilityAlert");
    const trainBtn = document.getElementById("startTrainBtn");
    if (!box || !f) return;

    const disabledNote = f.disabled_indicators?.length
        ? `<div class="mt-1"><em>Note: ${f.disabled_indicators.join("; ")}</em></div>`
        : "";

    if (f.is_feasible) {
        box.className = "alert alert-info py-2 px-3 small mb-0 mt-2";
        box.innerHTML = `Usable rows: <strong>${f.usable_rows}</strong> of ${f.total_uploaded_rows} (${f.rows_removed_warmup} warm-up rows removed). Minimum required for lookback=${f.selected_lookback}: ${f.required_minimum_rows}.${disabledNote}`;
        box.classList.remove("d-none");
        if (trainBtn) trainBtn.disabled = false;
    } else {
        const recBtn = f.recommended_lookback
            ? `<button type="button" id="applyRecommendedLbBtn" class="btn btn-warning btn-sm py-0 px-2 ms-2 fw-semibold">Use Recommended (${f.recommended_lookback} days)</button>`
            : "";
        box.className = "alert alert-warning py-2 px-3 small mb-0 mt-2";
        box.innerHTML = `${f.message}${recBtn}${disabledNote}`;
        box.classList.remove("d-none");
        if (trainBtn) trainBtn.disabled = true;

        document.getElementById("applyRecommendedLbBtn")?.addEventListener("click", () => {
            document.getElementById("cfgLookback").value = String(f.recommended_lookback);
            checkLookbackFeasibility();
        });
    }
}

async function refreshTrainingStatusAndResults() {
    const res = await apiRequest("/model/status");
    const training = res.training;

    updateTrainingUI(training, res.artifacts_ready);

    if (training.status === "running") {
        startPollingTraining();
        return;
    }

    if (res.artifacts_ready) {
        document.getElementById("generateForecastBtn").disabled = false;
        await loadEvaluationAndCharts();
    } else {
        document.getElementById("generateForecastBtn").disabled = true;
    }
}

function updateTrainingUI(training, artifactsReady) {
    const statusBadge = document.getElementById("trainStatusBadge");
    const artifactBadge = document.getElementById("modelArtifactBadge");
    const epochText = document.getElementById("trainEpochText");
    const durationText = document.getElementById("trainDurationText");
    const progressBar = document.getElementById("trainProgressBar");
    const trainBtn = document.getElementById("startTrainBtn");
    const alertBox = document.getElementById("trainAlert");

    const cur = training.current_epoch || 0;
    const tot = training.total_epochs || 0;
    const pct = tot > 0 ? Math.min(100, Math.round((cur / tot) * 100)) : 0;

    epochText.textContent = `${cur} / ${tot}`;
    durationText.textContent = training.duration_seconds !== null ? `${training.duration_seconds}s` : "—";
    progressBar.style.width = `${pct}%`;
    progressBar.textContent = `${pct}%`;

    document.getElementById("trainLatestLoss").textContent = training.latest_loss !== null ? training.latest_loss.toFixed(6) : "—";
    document.getElementById("trainLatestValLoss").textContent = training.latest_val_loss !== null ? training.latest_val_loss.toFixed(6) : "—";
    document.getElementById("trainLatestMae").textContent = training.latest_mae !== null ? training.latest_mae.toFixed(6) : "—";
    document.getElementById("trainLatestValMae").textContent = training.latest_val_mae !== null ? training.latest_val_mae.toFixed(6) : "—";

    if (artifactsReady) {
        artifactBadge.className = "badge badge-soft-success px-3 py-2";
        artifactBadge.textContent = "Trained Model Ready";
    } else {
        artifactBadge.className = "badge badge-soft-warning px-3 py-2";
        artifactBadge.textContent = "Model Not Trained for Active Dataset";
    }

    if (training.status === "running") {
        statusBadge.className = "badge badge-soft-blue";
        statusBadge.textContent = "Training...";
        trainBtn.disabled = true;
        progressBar.classList.add("progress-bar-striped", "progress-bar-animated");
        alertBox.classList.add("d-none");
    } else if (training.status === "completed") {
        statusBadge.className = "badge badge-soft-success";
        statusBadge.textContent = "Completed";
        trainBtn.disabled = false;
        progressBar.classList.remove("progress-bar-striped", "progress-bar-animated");
        progressBar.style.width = "100%";
        progressBar.textContent = "100%";
    } else if (training.status === "failed") {
        statusBadge.className = "badge badge-soft-danger";
        statusBadge.textContent = "Failed";
        trainBtn.disabled = false;
        progressBar.classList.remove("progress-bar-striped", "progress-bar-animated");
        alertBox.className = "alert alert-danger mb-0 small";
        alertBox.textContent = training.error || "Training failed.";
        alertBox.classList.remove("d-none");
    } else {
        statusBadge.className = "badge bg-secondary-subtle text-secondary";
        statusBadge.textContent = "Idle";
        trainBtn.disabled = false;
        progressBar.classList.remove("progress-bar-striped", "progress-bar-animated");
    }

    if (training.history && training.history.length > 0) {
        renderLossChart(training.history);
    }
}

async function startTraining() {
    const alertBox = document.getElementById("trainAlert");
    alertBox.classList.add("d-none");

    const payload = {
        lookback_window: Number(document.getElementById("cfgLookback").value),
        epochs: Number(document.getElementById("cfgEpochs").value),
        batch_size: Number(document.getElementById("cfgBatchSize").value),
        learning_rate: Number(document.getElementById("cfgLearningRate").value),
        loss: document.getElementById("cfgLoss")?.value || "huber",
        forecast_horizon: Number(document.getElementById("cfgHorizon").value),
    };

    try {
        const res = await apiRequest("/model/train", {
            method: "POST",
            body: JSON.stringify(payload),
        });
        updateTrainingUI(res.training, false);
        startPollingTraining();
    } catch (err) {
        alertBox.className = "alert alert-danger mb-0 small";
        alertBox.textContent = err.message;
        alertBox.classList.remove("d-none");
    }
}

function startPollingTraining() {
    if (trainingPollTimer) clearInterval(trainingPollTimer);
    trainingPollTimer = setInterval(async () => {
        try {
            const res = await apiRequest("/model/status");
            updateTrainingUI(res.training, res.artifacts_ready);

            if (res.training.status !== "running") {
                clearInterval(trainingPollTimer);
                trainingPollTimer = null;
                if (res.training.status === "completed" && res.artifacts_ready) {
                    document.getElementById("generateForecastBtn").disabled = false;
                    await loadEvaluationAndCharts();
                }
            }
        } catch (err) {
            console.error("Polling error:", err);
        }
    }, 1500);
}

async function loadEvaluationAndCharts() {
    try {
        const evalData = await apiRequest("/model/evaluation");
        document.getElementById("evaluationSection")?.classList.remove("d-none");

        const m = evalData.metrics || {};
        document.getElementById("evalMae").textContent = formatCurrencyINR(m.mae);
        document.getElementById("evalRmse").textContent = formatCurrencyINR(m.rmse);
        document.getElementById("evalMape").textContent = m.mape !== null ? `${formatNumber(m.mape, 2)}%` : "—";
        document.getElementById("evalR2").textContent = m.r2 !== null ? formatNumber(m.r2, 4) : "—";
        document.getElementById("evalTestSize").textContent = `${formatInteger(m.test_samples)} days`;
        document.getElementById("evalDirAcc").textContent =
            m.directional_accuracy !== null ? `Directional Accuracy: ${formatNumber(m.directional_accuracy, 1)}%` : "—";

        const split = evalData.split_info || {};
        const dsRange = split.dataset_date_range || {};
        const testRange = split.test_period || {};
        document.getElementById("evalPeriodBadge").textContent =
            `Dataset: ${dsRange.start || "—"} to ${dsRange.end || "—"} | Test Period: ${testRange.start || "—"} to ${testRange.end || "—"}`;

        const tp = evalData.test_predictions || {};
        renderActualVsPredChart(tp);
        renderErrorChart(tp);
        renderBaselineComparison(evalData.baseline_comparison);
        renderFeatureImportanceChart(evalData.feature_importance);
        renderTechnicalIndicatorCharts(evalData.technical_indicators_tail);

        const histRes = await apiRequest("/model/training-history");
        if (histRes.history) {
            renderLossChart(histRes.history);
        }
    } catch (err) {
        console.error("Failed to load evaluation:", err);
    }
}

async function generateForecast() {
    const horizon = Number(document.getElementById("cfgHorizon").value);
    const btn = document.getElementById("generateForecastBtn");
    const alertBox = document.getElementById("forecastAlert");
    alertBox.classList.add("d-none");
    btn.disabled = true;
    btn.textContent = "Forecasting...";

    try {
        const res = await apiRequest("/prediction/forecast", {
            method: "POST",
            body: JSON.stringify({ horizon }),
        });

        document.getElementById("forecastLatestClose").textContent = formatCurrencyINR(res.latest_historical_close);
        document.getElementById("forecastLatestDate").textContent = res.latest_historical_date || "—";
        document.getElementById("forecastHorizonDisplay").textContent = `${res.horizon_trading_days}`;

        const tbody = document.getElementById("forecastTableBody");
        tbody.innerHTML = (res.forecasts || [])
            .map(
                (row) => `
                <tr>
                    <td>T+${row.trading_day}</td>
                    <td>${row.projected_date}</td>
                    <td class="text-end fw-semibold text-primary">${formatCurrencyINR(row.predicted_close)}</td>
                </tr>
            `
            )
            .join("");

        const disc = document.getElementById("forecastDisclaimer");
        disc.textContent = res.uncertainty_disclaimer || "";
        disc.classList.remove("d-none");

        renderFutureForecastChart(res);
    } catch (err) {
        alertBox.className = "alert alert-danger small mb-3";
        alertBox.textContent = err.message;
        alertBox.classList.remove("d-none");
    } finally {
        btn.disabled = false;
        btn.textContent = "Generate Forecast";
    }
}

function renderLossChart(history) {
    const ctx = document.getElementById("lossHistoryChart")?.getContext("2d");
    if (!ctx) return;
    if (lossChart) lossChart.destroy();

    lossChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: history.map((h) => `Epoch ${h.epoch}`),
            datasets: [
                {
                    label: "Training Loss (MSE)",
                    data: history.map((h) => h.loss),
                    borderColor: "#2563eb",
                    borderWidth: 2,
                    pointRadius: 1,
                    tension: 0.15,
                },
                {
                    label: "Validation Loss (MSE)",
                    data: history.map((h) => h.val_loss),
                    borderColor: "#b45309",
                    borderWidth: 2,
                    pointRadius: 1,
                    tension: 0.15,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { title: { display: true, text: "MSE Loss" } },
            },
        },
    });
}

function renderActualVsPredChart(tp) {
    const ctx = document.getElementById("actualVsPredChart")?.getContext("2d");
    if (!ctx) return;
    if (actualVsPredChart) actualVsPredChart.destroy();

    actualVsPredChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: tp.dates || [],
            datasets: [
                {
                    label: "Actual Close (₹)",
                    data: tp.actual_prices || [],
                    borderColor: "#0b192c",
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.1,
                },
                {
                    label: "Predicted Close (₹)",
                    data: tp.predicted_prices || [],
                    borderColor: "#2563eb",
                    borderDash: [5, 3],
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.1,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            scales: {
                x: { ticks: { maxTicksLimit: 8 } },
                y: { title: { display: true, text: "Price (₹)" } },
            },
        },
    });
}

function renderErrorChart(tp) {
    const ctx = document.getElementById("predictionErrorChart")?.getContext("2d");
    if (!ctx) return;
    if (errorChart) errorChart.destroy();

    const errors = tp.errors || [];
    errorChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: tp.dates || [],
            datasets: [
                {
                    label: "Prediction Error (Predicted - Actual, ₹)",
                    data: errors,
                    backgroundColor: errors.map((e) => (e >= 0 ? "rgba(37, 99, 235, 0.7)" : "rgba(185, 28, 28, 0.7)")),
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxTicksLimit: 10 } },
                y: { title: { display: true, text: "Error (₹)" } },
            },
        },
    });
}

function renderFutureForecastChart(res) {
    const ctx = document.getElementById("futureForecastChart")?.getContext("2d");
    if (!ctx) return;
    if (futureForecastChart) futureForecastChart.destroy();

    const histDates = res.historical_tail?.dates || [];
    const histClose = res.historical_tail?.close || [];
    const forecastLabels = (res.forecasts || []).map((f) => f.projected_date);
    const forecastPrices = (res.forecasts || []).map((f) => f.predicted_close);

    const allLabels = [...histDates, ...forecastLabels];
    const histSeries = [...histClose, ...new Array(forecastLabels.length).fill(null)];
    const padPrefix = new Array(Math.max(0, histDates.length - 1)).fill(null);
    const lastHist = histClose.length > 0 ? histClose[histClose.length - 1] : null;
    const forecastSeries = [...padPrefix, lastHist, ...forecastPrices];

    const upperVals = (res.forecasts || []).map((f) => f.upper_95 ?? f.predicted_close);
    const lowerVals = (res.forecasts || []).map((f) => f.lower_95 ?? f.predicted_close);
    const upperSeries = [...padPrefix, lastHist, ...upperVals];
    const lowerSeries = [...padPrefix, lastHist, ...lowerVals];

    futureForecastChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: allLabels,
            datasets: [
                {
                    label: "Historical Actual Close (₹)",
                    data: histSeries,
                    borderColor: "#0b192c",
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.1,
                },
                {
                    label: "95% Upper Uncertainty Band",
                    data: upperSeries,
                    borderColor: "rgba(37, 99, 235, 0.25)",
                    borderDash: [2, 2],
                    borderWidth: 1,
                    pointRadius: 0,
                    fill: false,
                },
                {
                    label: "Future Forecast (₹)",
                    data: forecastSeries,
                    borderColor: "#2563eb",
                    backgroundColor: "rgba(37, 99, 235, 0.12)",
                    borderDash: [6, 4],
                    borderWidth: 2.5,
                    pointRadius: 3,
                    fill: "-1",
                    tension: 0.15,
                },
                {
                    label: "95% Lower Uncertainty Band",
                    data: lowerSeries,
                    borderColor: "rgba(37, 99, 235, 0.25)",
                    backgroundColor: "rgba(37, 99, 235, 0.08)",
                    borderDash: [2, 2],
                    borderWidth: 1,
                    pointRadius: 0,
                    fill: "-1",
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            scales: {
                x: { ticks: { maxTicksLimit: 10 } },
                y: { title: { display: true, text: "Price (₹)" } },
            },
        },
    });
}

function renderBaselineComparison(comp) {
    const tbody = document.getElementById("baselineComparisonBody");
    if (!tbody || !comp) return;
    const rows = [
        { name: "Upgraded Stacked LSTM", m: comp.lstm || {}, cls: "fw-semibold text-primary" },
        { name: "Last-Value Persistence", m: comp.persistence || {}, cls: "" },
        { name: "SMA-20 Baseline", m: comp.sma_20 || {}, cls: "" },
    ];
    tbody.innerHTML = rows
        .map(
            (r) => `
            <tr class="${r.cls}">
                <td>${r.name}</td>
                <td class="text-end">${formatNumber(r.m.mae, 2)}</td>
                <td class="text-end">${formatNumber(r.m.rmse, 2)}</td>
                <td class="text-end">${r.m.mape !== null && r.m.mape !== undefined ? formatNumber(r.m.mape, 2) + "%" : "—"}</td>
                <td class="text-end">${r.m.r2 !== null && r.m.r2 !== undefined ? formatNumber(r.m.r2, 4) : "—"}</td>
                <td class="text-end">${r.m.directional_accuracy !== null && r.m.directional_accuracy !== undefined ? formatNumber(r.m.directional_accuracy, 1) + "%" : "—"}</td>
            </tr>
        `
        )
        .join("");
}

function renderFeatureImportanceChart(items) {
    const ctx = document.getElementById("featureImportanceChart")?.getContext("2d");
    if (!ctx || !items || !items.length) return;
    if (featureImpChart) featureImpChart.destroy();
    const top = items.slice(0, 10);
    featureImpChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: top.map((i) => i.feature),
            datasets: [
                {
                    label: "Contribution (%)",
                    data: top.map((i) => i.contribution_percent),
                    backgroundColor: "rgba(37, 99, 235, 0.78)",
                },
            ],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { title: { display: true, text: "Relative Importance (%)" } } },
        },
    });
}

function renderTechnicalIndicatorCharts(ind) {
    if (!ind || !ind.dates || !ind.dates.length) return;

    const indCtx = document.getElementById("indicatorsChart")?.getContext("2d");
    if (indCtx) {
        if (indicatorsChart) indicatorsChart.destroy();
        indicatorsChart = new Chart(indCtx, {
            type: "line",
            data: {
                labels: ind.dates,
                datasets: [
                    { label: "Close (₹)", data: ind.close, borderColor: "#0b192c", borderWidth: 2, pointRadius: 0 },
                    { label: "SMA 20", data: ind.sma_20, borderColor: "#2563eb", borderWidth: 1.5, pointRadius: 0 },
                    { label: "SMA 50", data: ind.sma_50, borderColor: "#0f766e", borderWidth: 1.5, pointRadius: 0 },
                    { label: "BB Upper", data: ind.bb_upper, borderColor: "#94a3b8", borderDash: [3, 3], borderWidth: 1, pointRadius: 0 },
                    { label: "BB Lower", data: ind.bb_lower, borderColor: "#94a3b8", borderDash: [3, 3], borderWidth: 1, pointRadius: 0 },
                ],
            },
            options: { responsive: true, maintainAspectRatio: false, scales: { x: { ticks: { maxTicksLimit: 8 } } } },
        });
    }

    const rsiCtx = document.getElementById("rsiChart")?.getContext("2d");
    if (rsiCtx) {
        if (rsiChart) rsiChart.destroy();
        rsiChart = new Chart(rsiCtx, {
            type: "line",
            data: {
                labels: ind.dates,
                datasets: [
                    { label: "RSI (14)", data: ind.rsi_14, borderColor: "#2563eb", borderWidth: 1.8, pointRadius: 0 },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { x: { ticks: { maxTicksLimit: 6 } }, y: { min: 0, max: 100 } },
            },
        });
    }
}
