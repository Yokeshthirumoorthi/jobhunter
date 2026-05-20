import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config_loader import SearchConfig, load_config
from jsonl_io import seen_job_urls, write_jsonl

CONFIG_DIR = Path("/app/config")
OUTPUT_DIR = Path("/app/data")

# To bypass LinkedIn rate-limits, pass proxies=["http://user:pass@host:port", ...] to scrape_jobs.


def scrape_jobs_for_search(search: SearchConfig) -> pd.DataFrame:
    """Scrape every site/location in the search config into one DataFrame,
    deduplicated by job_url. Empty DataFrame when nothing was returned."""
    from jobspy import scrape_jobs

    per_location_frames: list[pd.DataFrame] = []
    for location in search.locations:
        print(f"Scraping {search.sites}: {search.term!r} in {location}...", flush=True)
        scraped = scrape_jobs(
            site_name=search.sites,
            search_term=search.term,
            location=location,
            results_wanted=search.results_per_location,
            hours_old=search.hours_old,
            linkedin_fetch_description=True,
        )
        print(f"  -> {len(scraped)} rows", flush=True)
        if not scraped.empty:
            scraped = scraped.copy()
            scraped["search_location"] = location
            per_location_frames.append(scraped)
    if not per_location_frames:
        return pd.DataFrame()
    return (
        pd.concat(per_location_frames, ignore_index=True)
        .dropna(subset=["job_url"])
        .drop_duplicates(subset=["job_url"])
        .reset_index(drop=True)
    )


def select_unseen_jobs(jobs: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """The subset of jobs whose job_url no earlier run recorded."""
    already_seen = seen_job_urls(data_dir)
    return jobs[~jobs["job_url"].isin(already_seen)].copy()


def create_run_directory(data_dir: Path) -> Path:
    """Create and return a fresh timestamped run directory (data/run_<UTC>)."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = data_dir / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = scrape_jobs_for_search(cfg.search)
    if jobs.empty:
        print("No jobs returned. Try again later, change sites in config/base.yaml, or add proxies.")
        return

    # Cross-run delta — taken before this run's dir exists, so it isn't counted.
    unseen_jobs = select_unseen_jobs(jobs, OUTPUT_DIR)
    run_dir = create_run_directory(OUTPUT_DIR)

    # jobs.jsonl: the full scrape (analyze input). jobs_new.jsonl: the delta —
    # or, under mode="all", the full scrape, so analyze treats every job as new.
    jobs_new = jobs if cfg.scrape.mode == "all" else unseen_jobs
    write_jsonl(jobs, run_dir / "jobs.jsonl")
    write_jsonl(jobs_new, run_dir / "jobs_new.jsonl")

    print(f"Run {run_dir.name}: {len(jobs)} jobs total, "
          f"{len(unseen_jobs)} new since last run (mode={cfg.scrape.mode}).")
    print(f"  jobs.jsonl      -> {len(jobs)} rows")
    print(f"  jobs_new.jsonl  -> {len(jobs_new)} rows")


if __name__ == "__main__":
    main()
