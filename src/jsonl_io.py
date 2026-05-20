"""JSONL I/O for scraped jobs.

A scrape run writes jobs.jsonl (full scrape) and jobs_new.jsonl (delta). Every
cell is coerced to a JSON-safe scalar; a record keeps whatever columns the
scraper produced. seen_job_urls reads prior runs back for cross-run dedup.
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


def read_jsonl(path: Path) -> list[JobRecord]:
    """Read a .jsonl file into a list of records. Missing file -> []."""
    if not path.exists():
        return []
    records: list[JobRecord] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def seen_job_urls(data_dir: Path) -> set[str]:
    """Every job_url recorded by prior runs (data_dir/run_*/jobs.jsonl)."""
    urls: set[str] = set()
    for path in sorted(data_dir.glob("run_*/jobs.jsonl")):
        for record in read_jsonl(path):
            url = record.get("job_url")
            if isinstance(url, str) and url:
                urls.add(url)
    return urls
