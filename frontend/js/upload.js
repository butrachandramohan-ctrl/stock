/**
 * Upload, Column Mapping, Validation, and Preprocessing workflow (upload.html).
 */

let selectedFile = null;
let currentSummaryState = null;
let activeDatasetId = null;

let exchangeSelect = null;
let industrySelect = null;
let countrySelect = null;
let suggestionTimer = null;

const REQUIRED_FIELDS = ["Date", "Open", "High", "Low", "Close", "Volume"];
const OPTIONAL_FIELDS = ["Adj Close"];

document.addEventListener("DOMContentLoaded", () => {
    initDropzone();
    initSearchableDropdowns();
    initButtons();
    loadExistingUploadState();
});

function initDropzone() {
    const dropzone = document.getElementById("uploadDropzone");
    const fileInput = document.getElementById("csvFileInput");
    const browseBtn = document.getElementById("browseFileBtn");

    if (!dropzone || !fileInput) return;

    browseBtn?.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropzone.addEventListener("click", () => fileInput.click());

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer?.files?.length) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", () => {
        if (fileInput.files?.length) {
            handleFileSelection(fileInput.files[0]);
        }
    });
}

function initButtons() {
    document.getElementById("uploadSubmitBtn")?.addEventListener("click", uploadSelectedFile);
    document.getElementById("saveMappingBtn")?.addEventListener("click", submitColumnMapping);
    document.getElementById("runPreprocessBtn")?.addEventListener("click", runPreprocessing);
    document.getElementById("saveProfileBtn")?.addEventListener("click", saveCompanyProfile);

    document.getElementById("profCompanyName")?.addEventListener("input", (e) => {
        clearTimeout(suggestionTimer);
        const query = e.target.value.trim();
        suggestionTimer = setTimeout(() => fetchCompanySuggestions(query), 250);
    });
}

function initSearchableDropdowns() {
    if (typeof TomSelect === "undefined") return;

    exchangeSelect = new TomSelect("#profExchange", {
        allowEmptyOption: true,
        placeholder: "Select exchange...",
        onChange: (val) => {
            const customEl = document.getElementById("profExchangeCustom");
            if (customEl) customEl.classList.toggle("d-none", val !== "Other");
        },
    });

    industrySelect = new TomSelect("#profIndustry", {
        allowEmptyOption: true,
        placeholder: "Search industry...",
        onChange: (val) => {
            const customEl = document.getElementById("profIndustryCustom");
            if (customEl) customEl.classList.toggle("d-none", val !== "Other");
        },
    });

    const countryOptions = (typeof ALL_COUNTRIES !== "undefined" ? ALL_COUNTRIES : ["India", "United States", "United Kingdom"])
        .map((c) => ({ value: c, text: c }));
    countrySelect = new TomSelect("#profCountry", {
        options: countryOptions,
        allowEmptyOption: true,
        maxOptions: 250,
        placeholder: "Search country...",
    });
}

async function fetchCompanySuggestions(query) {
    const box = document.getElementById("companySuggestionBox");
    if (!box) return;
    if (query.length < 2) {
        box.classList.add("d-none");
        box.innerHTML = "";
        return;
    }
    try {
        const res = await apiRequest(`/company/suggestions?q=${encodeURIComponent(query)}`);
        const items = res.suggestions || [];
        if (!items.length) {
            box.classList.add("d-none");
            box.innerHTML = "";
            return;
        }
        box.innerHTML = items
            .map(
                (s) =>
                    `<button type="button" class="btn btn-outline-primary btn-sm py-0 px-2 me-1 mb-1 suggestion-pill" data-company="${escapeHtml(s.company)}" data-exchange="${escapeHtml(s.exchange)}">${escapeHtml(s.company)} (${escapeHtml(s.exchange)})</button>`
            )
            .join("");
        box.classList.remove("d-none");

        box.querySelectorAll(".suggestion-pill").forEach((btn) => {
            btn.addEventListener("click", () => {
                const comp = btn.getAttribute("data-company");
                const ex = btn.getAttribute("data-exchange");
                if (comp) document.getElementById("profCompanyName").value = comp;
                if (exchangeSelect && ex) {
                    exchangeSelect.setValue(ex, true);
                }
            });
        });
    } catch {
        box.classList.add("d-none");
    }
}

function handleFileSelection(file) {
    const alertBox = document.getElementById("uploadAlert");
    alertBox.classList.add("d-none");

    if (!file.name.toLowerCase().endsWith(".csv")) {
        showUploadAlert("danger", "Invalid file format. Please select a .csv file.");
        selectedFile = null;
        document.getElementById("selectedFileInfo").classList.add("d-none");
        document.getElementById("uploadSubmitBtn").disabled = true;
        return;
    }

    if (file.size === 0) {
        showUploadAlert("danger", "The selected file is empty (0 bytes).");
        selectedFile = null;
        document.getElementById("selectedFileInfo").classList.add("d-none");
        document.getElementById("uploadSubmitBtn").disabled = true;
        return;
    }

    selectedFile = file;
    document.getElementById("selectedFileName").textContent = file.name;
    document.getElementById("selectedFileSize").textContent = formatBytes(file.size);
    document.getElementById("selectedFileInfo").classList.remove("d-none");
    document.getElementById("uploadSubmitBtn").disabled = false;
}

function showUploadAlert(type, message) {
    const alertBox = document.getElementById("uploadAlert");
    alertBox.className = `alert alert-${type} mt-3 mb-0`;
    alertBox.textContent = message;
    alertBox.classList.remove("d-none");
}

function uploadSelectedFile() {
    if (!selectedFile) return;

    const progressWrapper = document.getElementById("uploadProgressWrapper");
    const progressBar = document.getElementById("uploadProgressBar");
    const progressText = document.getElementById("uploadProgressText");
    const uploadBtn = document.getElementById("uploadSubmitBtn");

    const formData = new FormData();
    formData.append("file", selectedFile);

    progressWrapper.classList.remove("d-none");
    progressBar.style.width = "0%";
    progressBar.textContent = "0%";
    progressText.textContent = "Uploading dataset...";
    uploadBtn.disabled = true;

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${AppConfig.apiBase}/upload`, true);

    xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
            const pct = Math.round((event.loaded / event.total) * 100);
            progressBar.style.width = `${pct}%`;
            progressBar.textContent = `${pct}%`;
        }
    };

    xhr.onload = () => {
        uploadBtn.disabled = false;
        let data = {};
        try {
            data = JSON.parse(xhr.responseText);
        } catch {
            showUploadAlert("danger", "Server returned an invalid response.");
            progressWrapper.classList.add("d-none");
            return;
        }

        if (xhr.status >= 200 && xhr.status < 300) {
            progressBar.style.width = "100%";
            progressBar.textContent = "100%";
            progressText.textContent = "Upload complete.";
            showUploadAlert("success", data.message || "CSV uploaded successfully.");
            renderPostUploadWorkflow(data);
        } else {
            progressWrapper.classList.add("d-none");
            showUploadAlert("danger", data.error || `Upload failed (${xhr.status}).`);
        }
    };

    xhr.onerror = () => {
        uploadBtn.disabled = false;
        progressWrapper.classList.add("d-none");
        showUploadAlert("danger", "Network error while uploading CSV. Ensure the Flask backend is running.");
    };

    xhr.send(formData);
}

async function loadExistingUploadState() {
    try {
        const data = await apiRequest("/dataset/summary");
        if (!data.has_dataset) return;
        currentSummaryState = data;
        renderPostUploadWorkflow({
            dataset_id: data.dataset_id,
            original_filename: data.original_filename,
            file_size_bytes: data.file_size_bytes,
            status: data.status,
            needs_column_mapping: data.status === "awaiting_mapping",
            column_detection: data.column_detection,
            validation: data.validation_report,
            preprocessing_report: data.preprocessing_report,
            company_profile: data.company_profile,
        });
    } catch {
        // Backend offline or unavailable; handled by health indicator
    }
}

function renderPostUploadWorkflow(data) {
    const mappingCard = document.getElementById("columnMappingCard");
    const validationCard = document.getElementById("validationReportCard");
    const preprocessCard = document.getElementById("preprocessingCard");
    const profileCard = document.getElementById("companyProfileCard");

    if (data.dataset_id) {
        activeDatasetId = data.dataset_id;
        const dsLabel = document.getElementById("profileDatasetIdLabel");
        if (dsLabel) dsLabel.textContent = activeDatasetId;
        profileCard?.classList.remove("d-none");
    }

    if (data.company_profile) {
        populateCompanyProfileForm(data.company_profile);
    } else {
        clearCompanyProfileForm();
    }

    if (data.column_detection) {
        mappingCard.classList.remove("d-none");
        renderColumnMappingForm(data.column_detection, data.needs_column_mapping);
    }

    if (data.validation) {
        validationCard.classList.remove("d-none");
        renderValidationReport(data.validation);
        preprocessCard.classList.remove("d-none");
    } else {
        validationCard.classList.add("d-none");
        preprocessCard.classList.add("d-none");
    }

    if (data.preprocessing_report) {
        renderPreprocessingResult(data.preprocessing_report);
    }
}

function renderColumnMappingForm(detection, needsMapping) {
    const container = document.getElementById("columnMappingFields");
    const banner = document.getElementById("mappingBanner");
    const available = detection.available_columns || [];
    const currentMapping = detection.mapping || {};
    const ambiguous = detection.ambiguous || {};
    const missing = new Set(detection.missing_required || []);

    if (needsMapping) {
        banner.className = "alert alert-warning mb-3";
        banner.textContent = "Some required columns are missing or ambiguous. Please select the matching CSV column for each field below.";
    } else {
        banner.className = "alert alert-success mb-3";
        banner.textContent = "All required OHLCV columns were automatically identified. You may review or adjust them if needed.";
    }

    const allFields = [...REQUIRED_FIELDS, ...OPTIONAL_FIELDS];
    container.innerHTML = allFields
        .map((field) => {
            const isRequired = REQUIRED_FIELDS.includes(field);
            const isAmbiguous = Boolean(ambiguous[field]);
            const isMissing = missing.has(field);
            const selected = currentMapping[field] || "";

            let badge = "";
            if (isMissing) badge = '<span class="badge badge-soft-danger ms-2">Missing</span>';
            else if (isAmbiguous) badge = '<span class="badge badge-soft-warning ms-2">Ambiguous</span>';
            else if (selected) badge = '<span class="badge badge-soft-success ms-2">Detected</span>';

            const optionsHtml = [
                `<option value="">${isRequired ? "-- Select Column --" : "-- Optional (None) --"}</option>`,
                ...available.map(
                    (col) =>
                        `<option value="${escapeHtml(col)}" ${col === selected ? "selected" : ""}>${escapeHtml(col)}</option>`
                ),
            ].join("");

            return `
                <div class="col-md-4">
                    <label class="form-label fw-semibold small" for="map_${field.replace(/\s+/g, "_")}">
                        ${field}${isRequired ? ' <span class="text-danger">*</span>' : ""}${badge}
                    </label>
                    <select class="form-select form-select-sm mapping-select" data-target="${field}" id="map_${field.replace(/\s+/g, "_")}">
                        ${optionsHtml}
                    </select>
                </div>
            `;
        })
        .join("");
}

async function submitColumnMapping() {
    const selects = document.querySelectorAll(".mapping-select");
    const mapping = {};
    selects.forEach((sel) => {
        const target = sel.getAttribute("data-target");
        if (sel.value) {
            mapping[target] = sel.value;
        }
    });

    const btn = document.getElementById("saveMappingBtn");
    const alertBox = document.getElementById("mappingAlert");
    alertBox.classList.add("d-none");
    btn.disabled = true;

    try {
        const res = await apiRequest("/dataset/validate", {
            method: "POST",
            body: JSON.stringify({ column_mapping: mapping }),
        });
        alertBox.className = "alert alert-success mt-3 mb-0";
        alertBox.textContent = "Column mapping confirmed and validation completed.";
        alertBox.classList.remove("d-none");

        document.getElementById("validationReportCard").classList.remove("d-none");
        document.getElementById("preprocessingCard").classList.remove("d-none");
        renderValidationReport(res.validation);
    } catch (err) {
        alertBox.className = "alert alert-danger mt-3 mb-0";
        const details = err.payload?.mapping_errors?.length ? ` (${err.payload.mapping_errors.join(" ")})` : "";
        alertBox.textContent = `${err.message}${details}`;
        alertBox.classList.remove("d-none");
    } finally {
        btn.disabled = false;
    }
}

function renderValidationReport(val) {
    const statusBadge = document.getElementById("validationStatusBadge");
    const metricsGrid = document.getElementById("validationMetricsGrid");
    const issuesList = document.getElementById("validationIssuesList");

    if (val.status === "passed") {
        statusBadge.className = "badge badge-soft-success";
        statusBadge.textContent = "All Checks Passed";
    } else if (val.status === "passed_with_warnings") {
        statusBadge.className = "badge badge-soft-warning";
        statusBadge.textContent = "Passed with Warnings";
    } else {
        statusBadge.className = "badge badge-soft-danger";
        statusBadge.textContent = "Anomalies Detected";
    }

    const c = val.checks || {};
    const ohlc = c.ohlc_consistency || {};

    metricsGrid.innerHTML = `
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">Total Rows</div>
                <div class="fw-bold tabular-nums">${formatInteger(val.total_rows)}</div>
            </div>
        </div>
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">Invalid Dates</div>
                <div class="fw-bold tabular-nums">${formatInteger(c.invalid_dates ?? 0)}</div>
            </div>
        </div>
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">Missing Cells</div>
                <div class="fw-bold tabular-nums">${formatInteger(c.total_missing_values ?? 0)}</div>
            </div>
        </div>
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">Exact Duplicates</div>
                <div class="fw-bold tabular-nums">${formatInteger(c.exact_duplicates ?? 0)}</div>
            </div>
        </div>
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">OHLC Violations</div>
                <div class="fw-bold tabular-nums">${formatInteger(ohlc.total_violating_rows ?? 0)}</div>
            </div>
        </div>
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">Negative Volume</div>
                <div class="fw-bold tabular-nums">${formatInteger(c.negative_volume ?? 0)}</div>
            </div>
        </div>
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">Chronological</div>
                <div class="fw-bold">${val.is_chronological ? "Yes" : "No (Will Sort)"}</div>
            </div>
        </div>
        <div class="col-6 col-md-3">
            <div class="p-2 border rounded bg-light">
                <div class="small text-muted">Date Range</div>
                <div class="fw-bold small">${val.date_range?.start || "—"} to ${val.date_range?.end || "—"}</div>
            </div>
        </div>
    `;

    const allFindings = [...(val.issues || []), ...(val.warnings || [])];
    if (allFindings.length === 0) {
        issuesList.innerHTML = '<div class="alert alert-success mb-0 small">No anomalies, missing values, duplicates, or OHLC inconsistencies were found.</div>';
    } else {
        issuesList.innerHTML = allFindings
            .map((item) => {
                const cls = item.severity === "error" ? "danger" : item.severity === "warning" ? "warning" : "info";
                return `<div class="alert alert-${cls} py-2 px-3 mb-2 small"><strong>${escapeHtml(item.code)}:</strong> ${escapeHtml(item.message)}</div>`;
            })
            .join("");
    }
}

async function runPreprocessing() {
    const method = document.getElementById("missingMethodSelect")?.value || "ffill";
    const removeDuplicates = Boolean(document.getElementById("removeDuplicatesCheck")?.checked);
    const sortAscending = Boolean(document.getElementById("sortAscendingCheck")?.checked ?? true);
    const btn = document.getElementById("runPreprocessBtn");
    const alertBox = document.getElementById("preprocessAlert");

    alertBox.classList.add("d-none");
    btn.disabled = true;
    btn.textContent = "Processing...";

    try {
        const res = await apiRequest("/dataset/preprocess", {
            method: "POST",
            body: JSON.stringify({
                missing_method: method,
                remove_duplicates: removeDuplicates,
                sort_ascending: sortAscending,
            }),
        });
        alertBox.className = "alert alert-success mt-3 mb-0";
        alertBox.innerHTML = `${escapeHtml(res.message)} <a href="index.html" class="alert-link ms-2">View Dashboard &rarr;</a>`;
        alertBox.classList.remove("d-none");
        renderPreprocessingResult(res.preprocessing_report);
    } catch (err) {
        alertBox.className = "alert alert-danger mt-3 mb-0";
        alertBox.textContent = err.message;
        alertBox.classList.remove("d-none");
    } finally {
        btn.disabled = false;
        btn.textContent = "Run Preprocessing & Save Cleaned Dataset";
    }
}

function renderPreprocessingResult(report) {
    const box = document.getElementById("preprocessResultBox");
    if (!box || !report) return;
    box.classList.remove("d-none");
    box.innerHTML = `
        <div class="border rounded p-3 bg-light mt-3 small">
            <div class="fw-semibold text-dark mb-2">Last Preprocessing Summary</div>
            <div class="row g-2">
                <div class="col-sm-4">Rows: <strong>${formatInteger(report.initial_rows)}</strong> &rarr; <strong>${formatInteger(report.final_rows)}</strong></div>
                <div class="col-sm-4">Duplicates Removed: <strong>${formatInteger(report.duplicates_removed)}</strong></div>
                <div class="col-sm-4">Missing Cells: <strong>${formatInteger(report.missing_values_before)}</strong> &rarr; <strong>${formatInteger(report.missing_values_after)}</strong></div>
            </div>
            <div class="text-muted mt-2">${escapeHtml(report.leakage_prevention_note || "")}</div>
        </div>
    `;
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function clearCompanyProfileForm() {
    ["profCompanyName", "profBseCode", "profExchangeCustom", "profIndustryCustom", "profDescription", "profWebsite", "profProducts", "profInstructions"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.value = "";
    });
    document.getElementById("profExchangeCustom")?.classList.add("d-none");
    document.getElementById("profIndustryCustom")?.classList.add("d-none");
    document.getElementById("companySuggestionBox")?.classList.add("d-none");
    exchangeSelect?.clear(true);
    industrySelect?.clear(true);
    countrySelect?.clear(true);

    const badge = document.getElementById("profileStatusBadge");
    if (badge) {
        badge.className = "badge badge-soft-warning";
        badge.textContent = "Required";
    }
    document.getElementById("proceedAnalysisBtn")?.classList.add("disabled");
}

function populateCompanyProfileForm(p) {
    document.getElementById("profCompanyName").value = p.company_name || "";

    if (exchangeSelect) {
        const ex = p.exchange || "";
        if (ex && !exchangeSelect.options[ex]) {
            exchangeSelect.setValue("Other", true);
            const customEx = document.getElementById("profExchangeCustom");
            if (customEx) {
                customEx.value = ex;
                customEx.classList.remove("d-none");
            }
        } else {
            exchangeSelect.setValue(ex, true);
        }
    }

    if (industrySelect) {
        const ind = p.industry || "";
        if (ind && !industrySelect.options[ind]) {
            industrySelect.setValue("Other", true);
            const customInd = document.getElementById("profIndustryCustom");
            if (customInd) {
                customInd.value = ind;
                customInd.classList.remove("d-none");
            }
        } else {
            industrySelect.setValue(ind, true);
        }
    }

    if (countrySelect) {
        const c = p.country || "";
        if (c && !countrySelect.options[c]) {
            countrySelect.addOption({ value: c, text: c });
        }
        countrySelect.setValue(c, true);
    }

    document.getElementById("profDescription").value = p.company_description || "";
    if (document.getElementById("profBseCode")) document.getElementById("profBseCode").value = p.bse_code || "";
    document.getElementById("profWebsite").value = p.website || "";
    document.getElementById("profProducts").value = p.products_services || "";
    document.getElementById("profInstructions").value = p.research_instructions || "";

    const badge = document.getElementById("profileStatusBadge");
    if (badge) {
        badge.className = "badge badge-soft-success";
        badge.textContent = p.ticker ? `Saved (${p.ticker})` : `Saved (${p.company_name})`;
    }
    document.getElementById("proceedAnalysisBtn")?.classList.remove("disabled");
}

async function saveCompanyProfile() {
    const alertBox = document.getElementById("profileAlert");
    alertBox.classList.add("d-none");
    const btn = document.getElementById("saveProfileBtn");
    btn.disabled = true;

    const rawExchange = exchangeSelect ? exchangeSelect.getValue() : "";
    const exchange = rawExchange === "Other"
        ? (document.getElementById("profExchangeCustom")?.value || "").trim().toUpperCase()
        : rawExchange.trim().toUpperCase();

    const rawIndustry = industrySelect ? industrySelect.getValue() : "";
    const industry = rawIndustry === "Other"
        ? (document.getElementById("profIndustryCustom")?.value || "").trim()
        : rawIndustry.trim();

    const country = (countrySelect ? countrySelect.getValue() : "").trim();

    const payload = {
        dataset_id: activeDatasetId,
        company_name: document.getElementById("profCompanyName").value.trim(),
        bse_code: document.getElementById("profBseCode")?.value.trim() || "",
        exchange,
        industry,
        company_description: document.getElementById("profDescription").value.trim(),
        website: document.getElementById("profWebsite").value.trim(),
        country,
        products_services: document.getElementById("profProducts").value.trim(),
        research_instructions: document.getElementById("profInstructions").value.trim(),
    };

    try {
        const res = await apiRequest("/company/profile", {
            method: "POST",
            body: JSON.stringify(payload),
        });
        populateCompanyProfileForm(res.profile);
        alertBox.className = "alert alert-success mt-3 mb-0 small";
        alertBox.textContent = `Company profile saved for ${res.profile.company_name} (${res.profile.ticker}). You can now start Complete Analysis.`;
        alertBox.classList.remove("d-none");
    } catch (err) {
        alertBox.className = "alert alert-danger mt-3 mb-0 small";
        alertBox.textContent = err.message;
        alertBox.classList.remove("d-none");
    } finally {
        btn.disabled = false;
    }
}
