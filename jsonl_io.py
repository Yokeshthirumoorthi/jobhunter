"""JSONL output for scraped jobs.

A scrape run writes jobs.jsonl (full scrape) and jobs_new.jsonl (delta). Every
cell is coerced to a JSON-safe scalar; a record keeps whatever columns the
scraper produced.
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

# The only value types that appear in a jobs.jsonl record.
JsonScalar = str | int | float | bool | None
# One jobs.jsonl line: scraped-job column names -> JSON-safe scalars.
JobRecord = dict[str, JsonScalar]


def _is_missing(value: object) -> bool:
    """True for None or a pandas NA/NaN/NaT scalar."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def to_json_scalar(value: object) -> JsonScalar:
    """Coerce a single DataFrame cell to a JSON-safe scalar."""
    if _is_missing(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def to_record(row: pd.Series) -> JobRecord:
    """Convert a scraped-job row into a JSON-safe record."""
    return {str(col): to_json_scalar(val) for col, val in row.items()}


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    """Write each DataFrame row as one JSON object line to path."""
    with path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(to_record(row), ensure_ascii=False) + "\n")
