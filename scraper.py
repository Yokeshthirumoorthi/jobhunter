import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from jobspy import scrape_jobs

CONFIG_PATH = Path("/app/config.yaml")
OUTPUT_DIR = Path("/app/data")
SEEN_DB = OUTPUT_DIR / "seen.db"

DEFAULTS = {
    "search": {
        "term": "engineering manager",
        "locations": ["United States", "Canada"],
        "sites": ["linkedin"],
        "results_per_location": 10,
        "hours_old": 72,
    },
    "scrape": {"mode": "new"},
    "output": {"write_markdown": True},
    "seniority_buckets": [
        {"name": "vp", "pattern": r"\bvp\b|vice president"},
        {"name": "head", "pattern": "head of"},
        {"name": "director", "pattern": "director"},
        {"name": "senior-manager", "pattern": r"senior|\bsr\.|principal|staff"},
        {"name": "manager", "pattern": "manager|lead"},
    ],
}

# To bypass LinkedIn rate-limits, pass proxies=["http://user:pass@host:port", ...] to scrape_jobs.

FRONT_MATTER_FIELDS = [
    "title",
    "company",
    "location",
    "search_location",
    "job_url",
    "job_url_direct",
    "site",
    "date_posted",
    "job_type",
    "is_remote",
    "min_amount",
    "max_amount",
    "currency",
    "interval",
    "company_industry",
    "company_url",
]


def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        return {
            "search": dict(DEFAULTS["search"]),
            "scrape": dict(DEFAULTS["scrape"]),
            "output": dict(DEFAULTS["output"]),
            "seniority_buckets": [dict(b) for b in DEFAULTS["seniority_buckets"]],
        }
    with path.open() as f:
        loaded = yaml.safe_load(f) or {}
    cfg = dict(loaded)
    cfg["search"] = {**DEFAULTS["search"], **(loaded.get("search") or {})}
    cfg["scrape"] = {**DEFAULTS["scrape"], **(loaded.get("scrape") or {})}
    cfg["output"] = {**DEFAULTS["output"], **(loaded.get("output") or {})}
    cfg["seniority_buckets"] = loaded.get("seniority_buckets") or DEFAULTS["seniority_buckets"]
    return cfg


def slugify(value: str, max_len: int = 60) -> str:
    value = re.sub(r"[^\w\s-]", "", value or "").strip().lower()
    value = re.sub(r"[\s_-]+", "-", value)
    return (value or "job")[:max_len].strip("-")


def bucket_seniority(title: str, buckets: list[dict]) -> str:
    """First regex match wins; falls back to 'other'."""
    text = (title or "").lower()
    for bucket in buckets:
        if re.search(bucket["pattern"], text):
            return bucket["name"]
    return "other"


def _is_missing(v) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _json_safe(v):
    if _is_missing(v):
        return None
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v
    return str(v)


def yaml_value(v) -> str:
    if _is_missing(v):
        return '""'
    s = str(v).replace('"', '\\"')
    return f'"{s}"'


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            obj = {col: _json_safe(val) for col, val in row.items()}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_job_md(row: pd.Series, out_dir: Path) -> Path:
    company = slugify(str(row.get("company", "")))
    title = slugify(str(row.get("title", "")))
    job_id = str(row.get("id", "")) or slugify(str(row.get("job_url", "")))[-12:]
    filename = f"{company}__{title}__{job_id}.md"
    path = out_dir / filename

    lines = ["---"]
    for field in FRONT_MATTER_FIELDS:
        if field in row.index:
            lines.append(f"{field}: {yaml_value(row[field])}")
    lines.append("---")
    lines.append("")
    lines.append(f"# {row.get('title', '')} — {row.get('company', '')}")
    lines.append("")
    lines.append(f"**Location:** {row.get('location', '')}  ")
    lines.append(f"**Posted:** {row.get('date_posted', '')}  ")
    url = row.get("job_url", "")
    if url:
        lines.append(f"**Link:** [{url}]({url})")
    lines.append("")
    desc = row.get("description", "")
    if isinstance(desc, str) and desc.strip():
        lines.append("## Description")
        lines.append("")
        lines.append(desc.strip())
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_markdown_view(jobs: pd.DataFrame, run_dir: Path, buckets: list[dict]) -> int:
    """Optional human-browseable view: md/<seniority>/<location>/<file>.md."""
    md_root = run_dir / "md"
    count = 0
    for _, row in jobs.iterrows():
        seniority = bucket_seniority(str(row.get("title", "")), buckets)
        location = slugify(str(row.get("search_location", ""))) or "unknown"
        out_dir = md_root / seniority / location
        out_dir.mkdir(parents=True, exist_ok=True)
        write_job_md(row, out_dir)
        count += 1
    return count


def init_seen_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS seen_jobs (
            job_url      TEXT PRIMARY KEY,
            first_seen   TEXT NOT NULL,
            last_seen    TEXT NOT NULL,
            last_run_id  TEXT NOT NULL,
            title        TEXT,
            company      TEXT,
            site         TEXT
        )
        """
    )
    con.commit()
    return con


def upsert_seen(con: sqlite3.Connection, jobs: pd.DataFrame, run_id: str, now_iso: str) -> None:
    rows = [
        (
            str(r.get("job_url", "")),
            now_iso,
            now_iso,
            run_id,
            _json_safe(r.get("title")),
            _json_safe(r.get("company")),
            _json_safe(r.get("site")),
        )
        for _, r in jobs.iterrows()
    ]
    con.executemany(
        """
        INSERT INTO seen_jobs (job_url, first_seen, last_seen, last_run_id, title, company, site)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(job_url) DO UPDATE SET
            last_seen   = excluded.last_seen,
            last_run_id = excluded.last_run_id
        """,
        rows,
    )
    con.commit()


def main() -> None:
    cfg = load_config()
    search = cfg["search"]
    term = search["term"]
    locations = search["locations"]
    sites = search["sites"]
    results_per_location = search["results_per_location"]
    hours_old = search["hours_old"]
    mode = cfg["scrape"]["mode"]
    write_md = cfg["output"]["write_markdown"]
    buckets = cfg["seniority_buckets"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for location in locations:
        print(f"Scraping {sites}: {term!r} in {location}...", flush=True)
        df = scrape_jobs(
            site_name=sites,
            search_term=term,
            location=location,
            results_wanted=results_per_location,
            hours_old=hours_old,
            linkedin_fetch_description=True,
        )
        print(f"  -> {len(df)} rows", flush=True)
        if not df.empty:
            df = df.copy()
            df["search_location"] = location
            frames.append(df)

    if not frames:
        print("No jobs returned. Try again later, change sites in config.yaml, or add proxies.")
        return

    jobs = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["job_url"])
        .drop_duplicates(subset=["job_url"])
        .reset_index(drop=True)
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run_{timestamp}"
    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).isoformat()

    # Cross-run state. Snapshot existing URLs BEFORE any write to seen_jobs (PLAN R2).
    con = init_seen_db(SEEN_DB)
    existing_urls = {row[0] for row in con.execute("SELECT job_url FROM seen_jobs")}
    jobs_new = jobs[~jobs["job_url"].isin(existing_urls)].copy()
    upsert_seen(con, jobs, run_id, now_iso)
    con.close()

    # jobs.jsonl is the full scrape (analyze input). jobs_new.jsonl is the delta.
    # mode="all" treats every row as new; mode="new" filters against seen.db.
    delta = jobs if mode == "all" else jobs_new
    write_jsonl(jobs, run_dir / "jobs.jsonl")
    write_jsonl(delta, run_dir / "jobs_new.jsonl")

    md_count = write_markdown_view(jobs, run_dir, buckets) if write_md else 0

    print(f"Run {run_id}: {len(jobs)} jobs total, {len(jobs_new)} new since last run (mode={mode}).")
    print(f"  jobs.jsonl      -> {len(jobs)} rows")
    print(f"  jobs_new.jsonl  -> {len(delta)} rows")
    if write_md:
        print(f"  md/ view        -> {md_count} files under {run_dir / 'md'}")


if __name__ == "__main__":
    main()
