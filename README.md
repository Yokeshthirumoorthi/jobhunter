# jobhunter

Scrape LinkedIn Engineering Manager postings (US + Canada) into `./data/` via Docker.

## Usage

```sh
docker build -t jobhunter .
docker run --rm -v "$(pwd)/data:/app/data" jobhunter
```

Output: `data/linkedin_engineering_manager_<UTC-timestamp>.csv`.

## Config

Edit constants at the top of `scraper.py`:

- `SEARCH_TERM` — defaults to `"engineering manager"`
- `LOCATIONS` — defaults to `["United States", "Canada"]`
- `RESULTS_PER_LOCATION` — 50
- `HOURS_OLD` — 72

## Notes

LinkedIn aggressively rate-limits unauthenticated scraping. If you see 0 rows, wait and retry, or add `proxies=[...]` to the `scrape_jobs` call in `scraper.py`.
