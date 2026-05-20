import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from jobspy import scrape_jobs

CONFIG_PATH = Path("/app/config.yaml")
OUTPUT_DIR = Path("/app/data")

DEFAULTS = {
    "search": {
        "term": "engineering manager",
        "locations": ["United States", "Canada"],
        "sites": ["linkedin"],
        "results_per_location": 10,
        "hours_old": 72,
    },
}


def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        return {k: dict(v) for k, v in DEFAULTS.items()}
    with path.open() as f:
        loaded = yaml.safe_load(f) or {}
    search = {**DEFAULTS["search"], **(loaded.get("search") or {})}
    cfg = dict(loaded)
    cfg["search"] = search
    return cfg


# To bypass LinkedIn rate-limits, pass proxies=["http://user:pass@host:port", ...] below.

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


def slugify(value: str, max_len: int = 60) -> str:
    value = re.sub(r"[^\w\s-]", "", value or "").strip().lower()
    value = re.sub(r"[\s_-]+", "-", value)
    return (value or "job")[:max_len].strip("-")


def yaml_value(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return '""'
    s = str(v).replace('"', '\\"')
    return f'"{s}"'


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


def main() -> None:
    cfg = load_config()
    search = cfg["search"]
    term = search["term"]
    locations = search["locations"]
    sites = search["sites"]
    results_per_location = search["results_per_location"]
    hours_old = search["hours_old"]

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

    jobs = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["job_url"])
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUTPUT_DIR / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    for _, row in jobs.iterrows():
        write_job_md(row, run_dir)

    print(f"Wrote {len(jobs)} job markdown files to {run_dir}")


if __name__ == "__main__":
    main()
