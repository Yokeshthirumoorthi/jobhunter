import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from jobspy import scrape_jobs

from config_loader import load_config
from jsonl_writer import to_json_scalar, write_jsonl

CONFIG_DIR = Path("/app/config")
OUTPUT_DIR = Path("/app/data")
SEEN_DB = OUTPUT_DIR / "seen.db"

# To bypass LinkedIn rate-limits, pass proxies=["http://user:pass@host:port", ...] to scrape_jobs.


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
            to_json_scalar(r.get("title")),
            to_json_scalar(r.get("company")),
            to_json_scalar(r.get("site")),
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
    parser = argparse.ArgumentParser(description="Scrape job postings")
    parser.add_argument("--profile", required=True,
                        help="config profile name (config/<profile>.yaml)")
    args = parser.parse_args()
    try:
        cfg = load_config(CONFIG_DIR, args.profile)
    except Exception as e:  # FileNotFoundError | ValueError | ValidationError
        print(f"config error: {e}", file=sys.stderr)
        sys.exit(1)
    search = cfg.search
    term = search.term
    locations = search.locations
    sites = search.sites
    results_per_location = search.results_per_location
    hours_old = search.hours_old
    mode = cfg.scrape.mode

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
        print("No jobs returned. Try again later, change sites in config/base.yaml, or add proxies.")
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

    print(f"Run {run_id}: {len(jobs)} jobs total, {len(jobs_new)} new since last run (mode={mode}).")
    print(f"  jobs.jsonl      -> {len(jobs)} rows")
    print(f"  jobs_new.jsonl  -> {len(delta)} rows")


if __name__ == "__main__":
    main()
