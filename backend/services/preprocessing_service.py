"""Dataset preprocessing and statistical analysis service (Step 1).

Note: No global scaling/normalization is applied here to avoid data leakage.
Scaling parameters will be fitted strictly on training splits in Step 2.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from services.validation_service import _coerce_numeric, _parse_dates

VALID_MISSING_METHODS = {"drop", "ffill", "median"}
NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def preprocess_dataset(
    df: pd.DataFrame,
    missing_method: str = "ffill",
    remove_duplicates: bool = True,
    sort_ascending: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and standardize an uploaded Tata Steel dataset without data leakage.

    Args:
        df: Canonical-column DataFrame.
        missing_method: One of 'drop', 'ffill', or 'median'.
        remove_duplicates: Whether to drop exact duplicate rows after reporting.
        sort_ascending: Whether to sort chronologically by Date ascending.

    Returns:
        Tuple of (cleaned DataFrame, preprocessing report dictionary).
    """
    if missing_method not in VALID_MISSING_METHODS:
        raise ValueError(f"Unsupported missing value method '{missing_method}'. Choose from {sorted(VALID_MISSING_METHODS)}.")

    work = df.copy()
    initial_rows = int(len(work))

    # 1. Standardize Date column
    work["Date"] = _parse_dates(work["Date"])
    invalid_date_rows = int(work["Date"].isna().sum())
    if invalid_date_rows > 0:
        work = work.dropna(subset=["Date"])

    # 2. Coerce numeric columns cleanly
    present_numeric = [c for c in NUMERIC_COLUMNS + ["Adj Close"] if c in work.columns]
    for col in present_numeric:
        work[col] = _coerce_numeric(work[col])

    # 3. Sort chronologically before any time-dependent operations (prevents future leakage)
    if sort_ascending:
        work = work.sort_values(by="Date", ascending=True, kind="mergesort")

    # 4. Remove exact duplicate rows if configured
    exact_duplicates_found = int(work.duplicated().sum())
    duplicates_removed = 0
    if remove_duplicates and exact_duplicates_found > 0:
        work = work.drop_duplicates(keep="first")
        duplicates_removed = exact_duplicates_found

    # 5. Handle missing numerical values
    missing_before = int(work[present_numeric].isna().sum().sum())
    rows_dropped_missing = 0
    leading_rows_dropped = 0

    if missing_method == "drop":
        before_len = len(work)
        work = work.dropna(subset=[c for c in NUMERIC_COLUMNS if c in work.columns])
        rows_dropped_missing = int(before_len - len(work))
    elif missing_method == "ffill":
        # Strictly forward-fill only (past -> future). Never backfill from future values.
        work[present_numeric] = work[present_numeric].ffill()
        # If the earliest rows still have NaNs, drop only those leading incomplete rows
        required_num = [c for c in NUMERIC_COLUMNS if c in work.columns]
        before_len = len(work)
        work = work.dropna(subset=required_num)
        leading_rows_dropped = int(before_len - len(work))
    elif missing_method == "median":
        imputer = SimpleImputer(strategy="median")
        # Only impute columns that have at least one non-null value
        imputable_cols = [c for c in present_numeric if work[c].notna().any()]
        if imputable_cols:
            work[imputable_cols] = imputer.fit_transform(work[imputable_cols])
        required_num = [c for c in NUMERIC_COLUMNS if c in work.columns]
        before_len = len(work)
        work = work.dropna(subset=required_num)
        rows_dropped_missing = int(before_len - len(work))

    # Format Date as standard ISO YYYY-MM-DD string
    work["Date"] = work["Date"].dt.strftime("%Y-%m-%d")
    work = work.reset_index(drop=True)

    missing_after = int(work[present_numeric].isna().sum().sum()) if not work.empty else 0

    report = {
        "missing_method": missing_method,
        "remove_duplicates": remove_duplicates,
        "sorted_chronologically": sort_ascending,
        "initial_rows": initial_rows,
        "final_rows": int(len(work)),
        "invalid_date_rows_removed": invalid_date_rows,
        "exact_duplicates_found": exact_duplicates_found,
        "duplicates_removed": duplicates_removed,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "rows_dropped_missing": rows_dropped_missing + leading_rows_dropped,
        "normalization_applied": False,
        "leakage_prevention_note": "Chronological sort applied; forward-fill uses past values only; scaling deferred to Step 2 training split.",
    }

    return work, report


def compute_dataset_summary(df: pd.DataFrame, validation_report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute real overview and price statistics from the dataset."""
    if df is None or df.empty:
        return {}

    dates = _parse_dates(df["Date"]).dropna()
    close_series = _coerce_numeric(df["Close"]).dropna()
    volume_series = _coerce_numeric(df["Volume"]).dropna()

    # Ensure latest closing price corresponds to the latest chronological date
    latest_close = None
    if "Date" in df.columns and "Close" in df.columns:
        temp = pd.DataFrame({"Date": _parse_dates(df["Date"]), "Close": _coerce_numeric(df["Close"])}).dropna()
        if not temp.empty:
            temp = temp.sort_values("Date", ascending=True)
            latest_close = float(temp["Close"].iloc[-1])

    missing_values = int(df.isna().sum().sum())
    duplicate_records = int(df.duplicated().sum())
    if validation_report and "checks" in validation_report:
        checks = validation_report["checks"]
        missing_values = checks.get("total_missing_values", missing_values)
        duplicate_records = checks.get("exact_duplicates", duplicate_records)

    return {
        "overview": {
            "total_records": int(len(df)),
            "start_date": dates.min().strftime("%Y-%m-%d") if not dates.empty else None,
            "end_date": dates.max().strftime("%Y-%m-%d") if not dates.empty else None,
            "total_trading_days": int(dates.nunique()) if not dates.empty else 0,
            "number_of_columns": int(len(df.columns)),
            "missing_values": missing_values,
            "duplicate_records": duplicate_records,
        },
        "price_statistics": {
            "highest_close": round(float(close_series.max()), 2) if not close_series.empty else None,
            "lowest_close": round(float(close_series.min()), 2) if not close_series.empty else None,
            "average_close": round(float(close_series.mean()), 2) if not close_series.empty else None,
            "latest_close": round(latest_close, 2) if latest_close is not None else None,
            "average_volume": round(float(volume_series.mean()), 2) if not volume_series.empty else None,
        },
    }


def build_chart_data(df: pd.DataFrame) -> dict[str, Any]:
    """Build Chart.js-ready time series arrays from actual dataset rows."""
    if df is None or df.empty:
        return {"labels": [], "open": [], "high": [], "low": [], "close": [], "volume": []}

    work = df.copy()
    work["_parsed_date"] = _parse_dates(work["Date"])
    work = work.dropna(subset=["_parsed_date"]).sort_values("_parsed_date", ascending=True)

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in work.columns:
            work[col] = _coerce_numeric(work[col])

    def _to_list(col_name: str) -> list[Any]:
        if col_name not in work.columns:
            return []
        vals = work[col_name].replace([np.inf, -np.inf], np.nan)
        return [None if pd.isna(v) else round(float(v), 2) for v in vals]

    return {
        "labels": work["_parsed_date"].dt.strftime("%Y-%m-%d").tolist(),
        "open": _to_list("Open"),
        "high": _to_list("High"),
        "low": _to_list("Low"),
        "close": _to_list("Close"),
        "volume": _to_list("Volume"),
    }
