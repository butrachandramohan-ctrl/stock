"""CSV reading, column identification, and preview service."""

import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
OPTIONAL_COLUMNS = ["Adj Close"]

# Normalized alias sets for automatic column detection
COLUMN_ALIASES: dict[str, set[str]] = {
    "Date": {
        "date",
        "timestamp",
        "time",
        "datetime",
        "tradingdate",
        "tradedate",
        "dt",
    },
    "Open": {
        "open",
        "openprice",
        "openingprice",
        "openpx",
    },
    "High": {
        "high",
        "highprice",
        "highestprice",
        "dayhigh",
        "highpx",
    },
    "Low": {
        "low",
        "lowprice",
        "lowestprice",
        "daylow",
        "lowpx",
    },
    "Close": {
        "close",
        "closeprice",
        "closingprice",
        "closepx",
        "last",
        "ltp",
    },
    "Adj Close": {
        "adjclose",
        "adjustedclose",
        "adjclosingprice",
        "adjustedclosingprice",
    },
    "Volume": {
        "volume",
        "vol",
        "totaltradedquantity",
        "tradedvolume",
        "totalvolume",
        "shares",
        "qty",
        "noofshares",
        "no_of_shares",
    },
}


def _normalize_col_name(name: str) -> str:
    """Normalize a column header for alias matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def read_csv_file(file_path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame using safe encoding fallbacks."""
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            # Clean column names of leading/trailing whitespace
            df.columns = [str(c).strip() for c in df.columns]
            if df.empty or len(df.columns) == 0:
                raise ValueError("The uploaded CSV dataset contains no data rows.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Unable to parse CSV structure: {exc}") from exc

    raise ValueError(f"Unable to decode CSV file: {last_error}")


def identify_columns(
    columns: list[str],
    user_mapping: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Identify canonical stock columns from CSV headers or validate user mapping."""
    available = [str(c).strip() for c in columns]
    available_set = set(available)

    if user_mapping is not None:
        cleaned_mapping: dict[str, str] = {}
        used_sources: set[str] = set()
        errors: list[str] = []

        for canonical in REQUIRED_COLUMNS + OPTIONAL_COLUMNS:
            src = user_mapping.get(canonical)
            if not src:
                if canonical in REQUIRED_COLUMNS:
                    errors.append(f"Missing mapping for required column '{canonical}'.")
                continue
            if src not in available_set:
                errors.append(f"Mapped column '{src}' for '{canonical}' does not exist in CSV.")
                continue
            if src in used_sources:
                errors.append(f"Column '{src}' is mapped to multiple target fields.")
                continue
            cleaned_mapping[canonical] = src
            used_sources.add(src)

        return {
            "mapping": cleaned_mapping,
            "ambiguous": {},
            "missing_required": [c for c in REQUIRED_COLUMNS if c not in cleaned_mapping],
            "available_columns": available,
            "needs_user_mapping": len(errors) > 0,
            "mapping_errors": errors,
        }

    # Auto-detect columns
    normalized_lookup = {col: _normalize_col_name(col) for col in available}
    mapping: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    missing_required: list[str] = []
    claimed_sources: set[str] = set()

    # Detect Adj Close first so it isn't confused with Close
    for canonical in ["Adj Close"] + REQUIRED_COLUMNS:
        aliases = COLUMN_ALIASES[canonical]
        candidates = [
            col for col, norm in normalized_lookup.items()
            if norm in aliases and col not in claimed_sources
        ]
        if len(candidates) == 1:
            mapping[canonical] = candidates[0]
            claimed_sources.add(candidates[0])
        elif len(candidates) > 1:
            ambiguous[canonical] = candidates
        else:
            if canonical in REQUIRED_COLUMNS:
                missing_required.append(canonical)

    needs_user_mapping = bool(missing_required or ambiguous)

    return {
        "mapping": mapping,
        "ambiguous": ambiguous,
        "missing_required": missing_required,
        "available_columns": available,
        "needs_user_mapping": needs_user_mapping,
        "mapping_errors": [],
    }


def apply_column_mapping(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename mapped source columns to canonical names and preserve remaining columns."""
    rename_map = {src: canonical for canonical, src in mapping.items() if src in df.columns}
    renamed = df.rename(columns=rename_map).copy()
    ordered_canonical = [c for c in REQUIRED_COLUMNS + OPTIONAL_COLUMNS if c in renamed.columns]
    other_cols = [c for c in renamed.columns if c not in ordered_canonical]
    return renamed[ordered_canonical + other_cols]


def dataframe_to_records(df: pd.DataFrame, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """Convert a slice of a DataFrame into JSON-safe records."""
    total_rows = int(len(df))
    sliced = df.iloc[offset : offset + limit].copy()
    sliced = sliced.replace([np.inf, -np.inf], np.nan)
    records = sliced.where(pd.notnull(sliced), None).to_dict(orient="records")

    # Ensure native Python primitives for JSON serialization
    clean_records: list[dict[str, Any]] = []
    for row in records:
        clean_row = {}
        for k, v in row.items():
            if hasattr(v, "item"):
                v = v.item()
            if pd.isna(v) if not isinstance(v, (list, dict, str, bool, type(None))) else False:
                v = None
            clean_row[str(k)] = v
        clean_records.append(clean_row)

    return {
        "columns": [str(c) for c in df.columns],
        "rows": clean_records,
        "total_rows": total_rows,
        "offset": offset,
        "limit": limit,
    }
