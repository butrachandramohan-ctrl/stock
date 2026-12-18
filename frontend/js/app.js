/**
 * Shared API client, formatting helpers, and health indicator.
 */

/**
 * Centralized Backend API Configuration.
 * Set API_BASE_URL to your deployed Render backend URL (e.g. "https://your-service.onrender.com")
 * when hosting the frontend separately, or leave "" for same-origin Render deployment.
 */
const API_BASE_URL = (window.__API_BASE_URL__ || "").replace(/\/+$/, "");

function resolveApiBase() {
    if (API_BASE_URL) {
        return `${API_BASE_URL}/api`;
    }
    const isLocalHost =
        window.location.hostname === "127.0.0.1" ||
        window.location.hostname === "localhost";
    if (window.location.protocol === "file:" || (isLocalHost && window.location.port !== "5000")) {
        return "http://127.0.0.1:5000/api";
    }
    return `${window.location.origin}/api`;
}

const AppConfig = {
    apiBaseUrl: API_BASE_URL || window.location.origin,
    apiBase: resolveApiBase(),
};

async function apiRequest(path, options = {}) {
    const url = `${AppConfig.apiBase}${path}`;
    let response;
    try {
        response = await fetch(url, {
            ...options,
            headers: {
                ...(options.body && !(options.body instanceof FormData)
                    ? { "Content-Type": "application/json" }
                    : {}),
                ...(options.headers || {}),
            },
        });
    } catch {
        throw new Error("Unable to reach the backend API. Please check your connection or backend service status.");
    }

    const contentType = response.headers.get("content-type") || "";
    let data = null;
    if (contentType.includes("application/json")) {
        try {
            data = await response.json();
        } catch {
            data = { error: `Invalid JSON response from server (HTTP ${response.status}).` };
        }
    } else {
        const text = await response.text().catch(() => "");
        data = {
            error: `Unexpected non-JSON response from server (HTTP ${response.status}).`,
            raw: text.slice(0, 200),
        };
    }

    if (!response.ok) {
        const err = new Error(data?.error || `Request failed with status ${response.status}`);
        err.status = response.status;
        err.payload = data;
        throw err;
    }

    return data;
}

function formatNumber(val, decimals = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
        return "—";
    }
    return Number(val).toLocaleString("en-IN", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
    });
}

function formatInteger(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
        return "—";
    }
    return Number(val).toLocaleString("en-IN");
}

function formatCurrencyINR(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
        return "—";
    }
    return `₹${formatNumber(val, 2)}`;
}

function formatBytes(bytes) {
    if (bytes === null || bytes === undefined) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString("en-IN", {
        dateStyle: "medium",
        timeStyle: "short",
    });
}

function statusBadgeHtml(status) {
    switch (status) {
        case "processed":
            return '<span class="badge badge-soft-success">Processed &amp; Ready</span>';
        case "validated":
            return '<span class="badge badge-soft-blue">Validated (Raw)</span>';
        case "awaiting_mapping":
            return '<span class="badge badge-soft-warning">Awaiting Column Mapping</span>';
        default:
            return '<span class="badge bg-secondary-subtle text-secondary">No Dataset</span>';
    }
}

async function checkApiHealth() {
    const dot = document.getElementById("apiStatusDot");
    const text = document.getElementById("apiStatusText");
    if (!dot || !text) return;

    try {
        const health = await apiRequest("/health");
        if (health && health.status === "ok") {
            dot.classList.remove("offline");
            dot.classList.add("online");
            text.textContent = "API Online";
            return;
        }
        throw new Error("Unhealthy backend status");
    } catch {
        dot.classList.remove("online");
        dot.classList.add("offline");
        text.textContent = "API Offline";
    }
}

document.addEventListener("DOMContentLoaded", () => {
    checkApiHealth();
});
