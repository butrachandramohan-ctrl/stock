"""Background job coordinator for company research and market intelligence analysis."""

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services.company_research_service import load_cached_research, run_company_research
from services.gemini_service import GeminiServiceError
from services.intelligence_analysis_service import generate_intelligence_report

_intel_lock = threading.Lock()
_intel_job_state: dict[str, Any] = {
    "status": "idle",
    "active_task": None,
    "company_name": None,
    "ticker": None,
    "dataset_id": None,
    "started_at": None,
    "completed_at": None,
    "error": None,
    "error_code": None,
}


def get_intelligence_job_status() -> dict[str, Any]:
    """Return a thread-safe snapshot of the intelligence job state."""
    with _intel_lock:
        return dict(_intel_job_state)


def start_research_job(
    intelligence_folder: Path,
    company_profile: dict[str, Any],
    dataset_id: str,
    ttl_minutes: int,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Launch company intelligence research in a background thread."""
    company_name = company_profile["company_name"]
    ticker = company_profile["ticker"]
    with _intel_lock:
        if _intel_job_state["status"] == "running":
            raise RuntimeError("An intelligence job is already running.")
        _intel_job_state.update(
            {
                "status": "running",
                "active_task": "research",
                "company_name": company_name,
                "ticker": ticker,
                "dataset_id": dataset_id,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "error": None,
                "error_code": None,
            }
        )

    def _worker():
        try:
            run_company_research(
                intelligence_folder=intelligence_folder,
                company_profile=company_profile,
                dataset_id=dataset_id,
                ttl_minutes=ttl_minutes,
                force_refresh=force_refresh,
            )
            with _intel_lock:
                _intel_job_state["status"] = "completed"
                _intel_job_state["completed_at"] = datetime.now(timezone.utc).isoformat()
        except GeminiServiceError as exc:
            with _intel_lock:
                _intel_job_state["status"] = "failed"
                _intel_job_state["error"] = f"[{exc.error_category}] {exc}"
                _intel_job_state["error_code"] = exc.status_code
                _intel_job_state["completed_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            with _intel_lock:
                _intel_job_state["status"] = "failed"
                _intel_job_state["error"] = str(exc)
                _intel_job_state["error_code"] = 500
                _intel_job_state["completed_at"] = datetime.now(timezone.utc).isoformat()

    threading.Thread(target=_worker, daemon=True).start()
    return get_intelligence_job_status()


def start_analysis_job(
    state_file: Path,
    processed_folder: Path,
    models_folder: Path,
    intelligence_folder: Path,
    company_profile: dict[str, Any],
    dataset_id: str,
    ttl_minutes: int,
    force_refresh_research: bool = False,
) -> dict[str, Any]:
    """Launch market intelligence synthesis (auto-running research if missing/expired)."""
    company_name = company_profile["company_name"]
    ticker = company_profile["ticker"]
    with _intel_lock:
        if _intel_job_state["status"] == "running":
            raise RuntimeError("An intelligence job is already running.")
        _intel_job_state.update(
            {
                "status": "running",
                "active_task": "analyze",
                "company_name": company_name,
                "ticker": ticker,
                "dataset_id": dataset_id,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "error": None,
                "error_code": None,
            }
        )

    def _worker():
        try:
            research = None
            if not force_refresh_research:
                cached = load_cached_research(
                    intelligence_folder,
                    company_name=company_name,
                    ticker=ticker,
                    dataset_id=dataset_id,
                    ttl_minutes=ttl_minutes,
                )
                if cached and not cached.get("cache_expired", True):
                    research = cached

            if research is None:
                research = run_company_research(
                    intelligence_folder=intelligence_folder,
                    company_profile=company_profile,
                    dataset_id=dataset_id,
                    ttl_minutes=ttl_minutes,
                    force_refresh=force_refresh_research,
                )

            generate_intelligence_report(
                research=research,
                state_file=state_file,
                processed_folder=processed_folder,
                models_folder=models_folder,
                intelligence_folder=intelligence_folder,
                company_name=company_name,
                ticker=ticker,
                dataset_id=dataset_id,
            )
            with _intel_lock:
                _intel_job_state["status"] = "completed"
                _intel_job_state["completed_at"] = datetime.now(timezone.utc).isoformat()
        except GeminiServiceError as exc:
            with _intel_lock:
                _intel_job_state["status"] = "failed"
                _intel_job_state["error"] = f"[{exc.error_category}] {exc}"
                _intel_job_state["error_code"] = exc.status_code
                _intel_job_state["completed_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            with _intel_lock:
                _intel_job_state["status"] = "failed"
                _intel_job_state["error"] = str(exc)
                _intel_job_state["error_code"] = 500
                _intel_job_state["completed_at"] = datetime.now(timezone.utc).isoformat()

    threading.Thread(target=_worker, daemon=True).start()
    return get_intelligence_job_status()
