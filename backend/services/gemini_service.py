"""Backend-only Google Gemini API client using the official google-genai SDK."""

import json
import os
import re
import time
from typing import Any, Optional

from services.source_validation_service import extract_grounding_sources


class GeminiServiceError(RuntimeError):
    """Sanitized Gemini API error that never exposes API keys or secrets."""

    def __init__(self, message: str, status_code: int = 502, error_category: str = "API_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.error_category = error_category


_last_connection_status: dict[str, Any] = {
    "tested": False,
    "connected": False,
    "message": "Connection not tested yet.",
    "error": None,
}


def is_sdk_available() -> bool:
    """Return True if google-genai SDK is importable."""
    try:
        from google import genai  # noqa: F401
        return True
    except ImportError:
        return False


def get_gemini_config() -> dict[str, Any]:
    """Return current Gemini configuration without ever exposing the API key."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    model_name = env_model or "gemini-3.5-flash-lite"
    configured = bool(api_key and api_key != "YOUR_GEMINI_API_KEY")
    return {
        "configured": configured,
        "sdk_available": is_sdk_available(),
        "model": model_name,
        "model_configured": bool(env_model),
        "connection_test": dict(_last_connection_status),
    }


def test_gemini_connection() -> dict[str, Any]:
    """Run a lightweight live Gemini API connection test without exposing secrets."""
    global _last_connection_status
    cfg = get_gemini_config()
    if not cfg["sdk_available"]:
        _last_connection_status = {
            "tested": True,
            "connected": False,
            "message": "google-genai SDK is not installed.",
            "error": "Missing google-genai package.",
        }
        return dict(_last_connection_status)
    if not cfg["configured"]:
        _last_connection_status = {
            "tested": True,
            "connected": False,
            "message": "GEMINI_API_KEY is not configured.",
            "error": "Missing GEMINI_API_KEY in .env.",
        }
        return dict(_last_connection_status)

    try:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=20000))
        response = client.models.generate_content(
            model=cfg["model"],
            contents="Respond with: Gemini API connection successful.",
        )
        text = (getattr(response, "text", "") or "").strip()
        _last_connection_status = {
            "tested": True,
            "connected": True,
            "message": text[:120] or "Gemini API connection successful.",
            "error": None,
        }
    except Exception as exc:
        classified = _classify_api_error(exc)
        _last_connection_status = {
            "tested": True,
            "connected": False,
            "message": "Gemini API connection failed.",
            "error": str(classified),
        }

    return dict(_last_connection_status)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from Gemini response text."""
    text = (raw_text or "").strip()
    if not text:
        raise GeminiServiceError("Gemini returned an empty response.", status_code=502)

    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    elif not text.startswith("{"):
        brace_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace_match:
            text = brace_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GeminiServiceError(f"Gemini returned malformed JSON: {exc}", status_code=502) from exc

    if not isinstance(parsed, dict):
        raise GeminiServiceError("Gemini response JSON root must be an object.", status_code=502)
    return parsed


def _redact_secrets(text: str) -> str:
    """Strip any potential API key patterns from error messages."""
    return re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", text)


def _extract_retry_delay_seconds(exc: Exception) -> Optional[float]:
    """Extract Retry-After or Google API RetryInfo.retryDelay in seconds if present."""
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        ra = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass

    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        err_obj = details.get("error", details)
        for item in err_obj.get("details", []) or []:
            if isinstance(item, dict) and "retryDelay" in item:
                m = re.match(r"^\s*(\d+(?:\.\d+)?)s\s*$", str(item["retryDelay"]))
                if m:
                    return float(m.group(1))
    return None


def _is_exhausted_daily_or_billing_quota(exc: Exception) -> bool:
    """Return True if 429 is an exhausted daily/billing quota rather than a short rate limit."""
    lower = str(exc).lower()
    if "perday" in lower or "check your plan and billing details" in lower or "limit: 0" in lower:
        return True
    return _extract_retry_delay_seconds(exc) is None


def _classify_api_error(exc: Exception) -> GeminiServiceError:
    """Map SDK exceptions to safe, actionable HTTP status codes and categories without leaking keys."""
    raw_msg = _redact_secrets(str(exc))
    lower = raw_msg.lower()
    code = getattr(exc, "code", None)

    if code == 400 or "invalid_argument" in lower:
        return GeminiServiceError(
            f"Invalid Gemini API request ({raw_msg[:180]}).",
            400,
            error_category="400 INVALID_ARGUMENT",
        )
    if code in (401, 403) or "api_key_invalid" in lower or "permission_denied" in lower or "unauthenticated" in lower:
        return GeminiServiceError(
            "Gemini API authentication or permission denied. Verify GEMINI_API_KEY and project permissions.",
            403 if code == 403 or "permission_denied" in lower else 401,
            error_category="403 PERMISSION_DENIED",
        )
    if code == 404 or "not_found" in lower:
        return GeminiServiceError(
            f"Configured GEMINI_MODEL is not available ({raw_msg[:200]}). Update GEMINI_MODEL in .env.",
            404,
            error_category="404 NOT_FOUND",
        )
    if code == 429 or "quota" in lower or "rate" in lower or "resource_exhausted" in lower:
        if _is_exhausted_daily_or_billing_quota(exc):
            return GeminiServiceError(
                "429 RESOURCE_EXHAUSTED: Billing or quota restriction on the current API project/feature. Check AI Studio plan and billing details.",
                429,
                error_category="429 RESOURCE_EXHAUSTED (Quota/Billing)",
            )
        delay = _extract_retry_delay_seconds(exc)
        hint = f" Retry after {int(delay)}s." if delay else ""
        return GeminiServiceError(
            f"429 RESOURCE_EXHAUSTED: Temporary rate limit reached.{hint}",
            429,
            error_category="429 RATE_LIMITED",
        )
    if code == 503 or "unavailable" in lower or "high demand" in lower:
        return GeminiServiceError(
            "Gemini model is temporarily experiencing high demand (503 UNAVAILABLE). Please retry shortly.",
            503,
            error_category="503 UNAVAILABLE",
        )
    if "timeout" in lower or "timed out" in lower or "deadline" in lower:
        return GeminiServiceError("Gemini API request timed out. Please retry.", 504, error_category="504 TIMEOUT")
    return GeminiServiceError(
        f"Gemini API service error ({type(exc).__name__}): {raw_msg[:200]}",
        502,
        error_category="API_ERROR",
    )


def generate_grounded_json(
    prompt: str,
    use_search_grounding: bool = True,
    timeout_seconds: Optional[int] = None,
) -> dict[str, Any]:
    """Call Gemini via google-genai SDK and return parsed JSON plus grounding metadata."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    timeout_s = timeout_seconds or int(os.getenv("GEMINI_TIMEOUT_SECONDS", "90"))

    if not api_key or api_key == "YOUR_GEMINI_API_KEY":
        raise GeminiServiceError("Gemini API key is not configured in backend .env.", status_code=503)

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_s * 1000),
    )

    def _call(with_search: bool):
        if with_search:
            config = types.GenerateContentConfig(
                temperature=0.2,
                tools=[types.Tool(google_search=types.GoogleSearch())],
            )
        else:
            config = types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
            )
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                if code == 503 and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                if code == 429 and not _is_exhausted_daily_or_billing_quota(exc) and attempt < 2:
                    delay = _extract_retry_delay_seconds(exc) or (2 * (attempt + 1))
                    time.sleep(min(delay, 15.0))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Gemini request failed after all retry attempts.")

    grounding_used = use_search_grounding
    grounding_fallback_reason = None
    try:
        response = _call(use_search_grounding)
    except Exception as exc:
        err_lower = str(exc).lower()
        code = getattr(exc, "code", None)
        is_grounding_blocked = use_search_grounding and (
            code == 429
            or "resource_exhausted" in err_lower
            or "tool" in err_lower
            or "search" in err_lower
            or "unsupported" in err_lower
        )
        # Fallback to standard JSON generation if Search Grounding tool is unsupported or quota-restricted
        if is_grounding_blocked:
            grounding_used = False
            grounding_fallback_reason = (
                "Google Search grounding unavailable on current API quota/tier; "
                "generated without live web search grounding."
            )
            try:
                response = _call(False)
            except Exception as inner_exc:
                raise _classify_api_error(inner_exc) from inner_exc
        else:
            raise _classify_api_error(exc) from exc

    raw_text = getattr(response, "text", "") or ""
    parsed_json = _extract_json_object(raw_text)
    grounding_sources, search_queries = extract_grounding_sources(response)

    return {
        "data": parsed_json,
        "grounding_used": grounding_used,
        "grounding_fallback_reason": grounding_fallback_reason,
        "grounding_sources": grounding_sources,
        "search_queries": search_queries,
        "model_used": model_name,
    }
