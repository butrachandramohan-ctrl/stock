"""Dataset validation service for Tata Steel OHLCV CSV datasets."""

from typing import Any

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse date strings into pandas Timestamps without silently guessing."""
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        return pd.to_datetime(series, errors="coerce")


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Coerce a series to numeric, handling commas in formatted numbers."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan, "-": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Run all 10 validation checks on a canonical-column DataFrame.

    Reports anomalies without modifying or deleting records.
    """
    issues: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if df is None or df.empty:
        return {
            "is_valid": False,
            "status": "failed",
            "total_rows": 0,
            "total_columns": 0,
            "issues": [{"code": "EMPTY_DATASET", "severity": "error", "message": "Dataset is empty (0 rows)."}],
            "warnings": [],
            "checks": {},
        }

    total_rows = int(len(df))
    total_columns = int(len(df.columns))

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        return {
            "is_valid": False,
            "status": "failed",
            "total_rows": total_rows,
            "total_columns": total_columns,
            "issues": [
                {
                    "code": "MISSING_REQUIRED_COLUMNS",
                    "severity": "error",
                    "message": f"Missing required columns: {', '.join(missing_cols)}",
                }
            ],
            "warnings": [],
            "checks": {"missing_required_columns": missing_cols},
        }

    # 1. Date parsing & invalid date detection
    raw_date_missing = int(df["Date"].isna().sum())
    parsed_dates = _parse_dates(df["Date"])
    invalid_date_mask = parsed_dates.isna()
    invalid_date_count = int(invalid_date_mask.sum())
    if invalid_date_count > 0:
        sample_indices = [int(i) + 1 for i in df.index[invalid_date_mask][:5]]
        issues.append(
            {
                "code": "INVALID_DATES",
                "severity": "warning",
                "count": invalid_date_count,
                "message": f"{invalid_date_count} row(s) have missing or unparseable Date values (sample rows: {sample_indices}).",
            }
        )

    # Chronological order check (informational)
    valid_dates = parsed_dates.dropna()
    is_sorted = bool(valid_dates.is_monotonic_increasing) if len(valid_dates) > 1 else True
    if not is_sorted:
        warnings.append(
            {
                "code": "UNSORTED_DATES",
                "severity": "info",
                "message": "Dataset is not sorted chronologically. Preprocessing will sort records by Date ascending.",
            }
        )

    # 2. Duplicate record detection
    exact_duplicates = int(df.duplicated().sum())
    duplicate_dates = int(parsed_dates.dropna().duplicated().sum())
    if exact_duplicates > 0:
        warnings.append(
            {
                "code": "EXACT_DUPLICATES",
                "severity": "warning",
                "count": exact_duplicates,
                "message": f"{exact_duplicates} exact duplicate record(s) detected.",
            }
        )
    if duplicate_dates > exact_duplicates:
        warnings.append(
            {
                "code": "DUPLICATE_DATES",
                "severity": "warning",
                "count": duplicate_dates,
                "message": f"{duplicate_dates} duplicate Date entries detected across rows.",
            }
        )

    # 3. Missing-value detection & numerical type validation
    present_numeric_cols = [c for c in NUMERIC_COLUMNS + ["Adj Close"] if c in df.columns]
    missing_by_column: dict[str, int] = {}
    non_numeric_by_column: dict[str, int] = {}
    numeric_df = pd.DataFrame(index=df.index)

    for col in df.columns:
        missing_by_column[str(col)] = int(df[col].isna().sum())

    for col in present_numeric_cols:
        raw_non_null = df[col].notna()
        coerced = _coerce_numeric(df[col])
        numeric_df[col] = coerced
        non_numeric_count = int((raw_non_null & coerced.isna()).sum())
        non_numeric_by_column[col] = non_numeric_count
        if non_numeric_count > 0:
            issues.append(
                {
                    "code": "NON_NUMERIC_VALUES",
                    "severity": "warning",
                    "column": col,
                    "count": non_numeric_count,
                    "message": f"Column '{col}' has {non_numeric_count} non-numeric value(s).",
                }
            )

    total_missing_values = int(sum(missing_by_column.values()))
    if total_missing_values > 0:
        warnings.append(
            {
                "code": "MISSING_VALUES",
                "severity": "warning",
                "count": total_missing_values,
                "message": f"{total_missing_values} missing cell(s) detected across columns.",
            }
        )

    # 4. Negative or non-positive stock-price detection & negative volume detection
    non_positive_prices: dict[str, int] = {}
    for col in [c for c in PRICE_COLUMNS + ["Adj Close"] if c in numeric_df.columns]:
        count = int((numeric_df[col] <= 0).sum())
        non_positive_prices[col] = count
        if count > 0:
            issues.append(
                {
                    "code": "NON_POSITIVE_PRICE",
                    "severity": "error",
                    "column": col,
                    "count": count,
                    "message": f"Column '{col}' contains {count} zero or negative price value(s).",
                }
            )

    negative_volume_count = int((numeric_df["Volume"] < 0).sum()) if "Volume" in numeric_df.columns else 0
    if negative_volume_count > 0:
        issues.append(
            {
                "code": "NEGATIVE_VOLUME",
                "severity": "error",
                "column": "Volume",
                "count": negative_volume_count,
                "message": f"Column 'Volume' contains {negative_volume_count} negative value(s).",
            }
        )

    # 5. OHLC consistency checks
    o = numeric_df["Open"]
    h = numeric_df["High"]
    l = numeric_df["Low"]
    c = numeric_df["Close"]

    all_ohlc_present = o.notna() & h.notna() & l.notna() & c.notna()
    high_lt_open = int((all_ohlc_present & (h < o)).sum())
    high_lt_close = int((all_ohlc_present & (h < c)).sum())
    high_lt_low = int((all_ohlc_present & (h < l)).sum())
    low_gt_open = int((all_ohlc_present & (l > o)).sum())
    low_gt_close = int((all_ohlc_present & (l > c)).sum())

    ohlc_violation_mask = all_ohlc_present & ((h < o) | (h < c) | (h < l) | (l > o) | (l > c))
    ohlc_violations = int(ohlc_violation_mask.sum())

    if ohlc_violations > 0:
        sample_rows = [int(i) + 1 for i in df.index[ohlc_violation_mask][:5]]
        issues.append(
            {
                "code": "OHLC_INCONSISTENCY",
                "severity": "error",
                "count": ohlc_violations,
                "message": (
                    f"{ohlc_violations} row(s) violate OHLC consistency "
                    f"(High < Open/Close/Low or Low > Open/Close/High; sample rows: {sample_rows})."
                ),
            }
        )

    has_blocking_errors = any(item["severity"] == "error" for item in issues)
    status = "passed_with_warnings" if (issues or warnings) and not has_blocking_errors else ("issues_found" if has_blocking_errors else "passed")

    start_date = valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None
    end_date = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None

    return {
        "is_valid": not has_blocking_errors,
        "status": status,
        "total_rows": total_rows,
        "total_columns": total_columns,
        "date_range": {"start": start_date, "end": end_date},
        "is_chronological": is_sorted,
        "issues": issues,
        "warnings": warnings,
        "checks": {
            "empty_dataset": False,
            "missing_required_columns": [],
            "invalid_dates": invalid_date_count,
            "raw_missing_dates": raw_date_missing,
            "exact_duplicates": exact_duplicates,
            "duplicate_dates": duplicate_dates,
            "total_missing_values": total_missing_values,
            "missing_by_column": missing_by_column,
            "non_numeric_by_column": non_numeric_by_column,
            "non_positive_prices": non_positive_prices,
            "negative_volume": negative_volume_count,
            "ohlc_consistency": {
                "total_violating_rows": ohlc_violations,
                "high_lt_open": high_lt_open,
                "high_lt_close": high_lt_close,
                "high_lt_low": high_lt_low,
                "low_gt_open": low_gt_open,
                "low_gt_close": low_gt_close,
            },
        },
    }
