"""SQLite persistence layer for structured analysis job state and history."""

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_analysis_db(db_path: Path) -> None:
    """Create the analysis_runs table if it does not already exist."""
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_runs (
                    analysis_id TEXT PRIMARY KEY,
                    company TEXT,
                    company_id TEXT,
                    dataset_id TEXT,
                    dataset_filename TEXT,
                    forecast_horizon INTEGER,
                    overall_status TEXT NOT NULL,
                    current_stage TEXT,
                    progress_percent INTEGER NOT NULL DEFAULT 0,
                    lstm_status TEXT,
                    lstm_progress INTEGER NOT NULL DEFAULT 0,
                    research_status TEXT,
                    research_progress INTEGER NOT NULL DEFAULT 0,
                    combined_status TEXT,
                    combined_progress INTEGER NOT NULL DEFAULT 0,
                    hybrid_status TEXT,
                    report_status TEXT,
                    error_message TEXT,
                    state_json TEXT NOT NULL,
                    created_at TEXT,
                    updated_at TEXT,
                    completed_at TEXT
                )
                """
            )
    finally:
        conn.close()


def upsert_analysis_record(db_path: Path, state: dict[str, Any]) -> None:
    """Persist or update an analysis run record atomically inside a transaction."""
    init_analysis_db(db_path)
    pipes = state.get("pipelines") or {}
    lstm = pipes.get("lstm") or {}
    research = pipes.get("research") or {}
    combined = pipes.get("combined") or {}
    reports = state.get("reports") or {}
    hybrid_out = (state.get("outputs") or {}).get("hybrid") or {}

    report_status = (
        "ready"
        if (reports.get("combined") or {}).get("ready")
        else "partial"
        if ((reports.get("lstm") or {}).get("ready") or (reports.get("research") or {}).get("ready"))
        else "pending"
    )
    hybrid_status = hybrid_out.get("hybrid_status") or combined.get("status") or "pending"

    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO analysis_runs (
                    analysis_id, company, company_id, dataset_id, dataset_filename,
                    forecast_horizon, overall_status, current_stage, progress_percent,
                    lstm_status, lstm_progress, research_status, research_progress,
                    combined_status, combined_progress, hybrid_status, report_status,
                    error_message, state_json, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(analysis_id) DO UPDATE SET
                    company = excluded.company,
                    company_id = excluded.company_id,
                    dataset_id = excluded.dataset_id,
                    dataset_filename = excluded.dataset_filename,
                    forecast_horizon = excluded.forecast_horizon,
                    overall_status = excluded.overall_status,
                    current_stage = excluded.current_stage,
                    progress_percent = excluded.progress_percent,
                    lstm_status = excluded.lstm_status,
                    lstm_progress = excluded.lstm_progress,
                    research_status = excluded.research_status,
                    research_progress = excluded.research_progress,
                    combined_status = excluded.combined_status,
                    combined_progress = excluded.combined_progress,
                    hybrid_status = excluded.hybrid_status,
                    report_status = excluded.report_status,
                    error_message = excluded.error_message,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at,
                    completed_at = excluded.completed_at
                """,
                (
                    state["analysis_id"],
                    state.get("company"),
                    state.get("company_id"),
                    state.get("dataset_id"),
                    state.get("dataset_filename"),
                    state.get("forecast_horizon"),
                    state.get("overall_status", "running"),
                    state.get("current_stage"),
                    int(state.get("progress_percent") or 0),
                    lstm.get("status"),
                    int(lstm.get("progress_percent") or 0),
                    research.get("status"),
                    int(research.get("progress_percent") or 0),
                    combined.get("status"),
                    int(combined.get("progress_percent") or 0),
                    hybrid_status,
                    report_status,
                    state.get("error"),
                    json.dumps(state, default=str),
                    state.get("created_at"),
                    state.get("updated_at"),
                    state.get("completed_at"),
                ),
            )
    finally:
        conn.close()


def get_analysis_record(db_path: Path, analysis_id: str) -> Optional[dict[str, Any]]:
    """Retrieve a full analysis state dict by exact analysis_id."""
    if not db_path.exists():
        return None
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT state_json FROM analysis_runs WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
        if not row:
            return None
        return json.loads(row["state_json"])
    finally:
        conn.close()


def list_analysis_records(db_path: Path) -> list[dict[str, Any]]:
    """List analysis run summaries ordered newest-first."""
    if not db_path.exists():
        return []
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT state_json FROM analysis_runs
            ORDER BY COALESCE(created_at, '') DESC
            """
        ).fetchall()
        runs: list[dict[str, Any]] = []
        for row in rows:
            try:
                data = json.loads(row["state_json"])
                runs.append(
                    {
                        "analysis_id": data.get("analysis_id"),
                        "company": data.get("company"),
                        "created_at": data.get("created_at"),
                        "overall_status": data.get("overall_status"),
                        "dataset_filename": data.get("dataset_filename"),
                        "forecast_horizon": data.get("forecast_horizon"),
                        "reports": data.get("reports", {}),
                    }
                )
            except (json.JSONDecodeError, TypeError):
                continue
        return runs
    finally:
        conn.close()


def delete_analysis_record(db_path: Path, analysis_id: str) -> bool:
    """Delete an analysis record by analysis_id inside a transaction."""
    if not db_path.exists():
        return False
    conn = _connect(db_path)
    try:
        with conn:
            cur = conn.execute(
                "DELETE FROM analysis_runs WHERE analysis_id = ?",
                (analysis_id,),
            )
            return cur.rowcount > 0
    finally:
        conn.close()
