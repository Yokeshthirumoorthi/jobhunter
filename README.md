# jobhunter

Scrape engineering-manager job postings from multiple boards, then analyze how
well your resume fits them. Everything runs in Docker; results land in `./data/`.

## Prerequisites

- Docker (Desktop or Engine)
- [`just`](https://github.com/casey/just) — `brew install just`

## Quick start

```sh
# 1. put your resume (plain markdown) here:
#    data/resumes/resume.md

# 2. (optional) edit config.yaml — search terms, locations, sites, thresholds

just build      # build the Docker image
just scrape     # scrape jobs into data/run_<timestamp>/
just analyze    # write gap analysis into the latest run dir
```

Or run the whole pipeline at once:

```sh
just all        # clean + scrape + analyze
```

## Recipes

| Recipe | What it does |
| --- | --- |
| `just build` | Build the `jobhunter` Docker image |
| `just scrape` | Scrape jobs → `data/run_<ts>/jobs.jsonl` (+ markdown view) |
| `just analyze` | Resume gap analysis → `gaps.csv`, `coverage.csv`, `themes.csv`, `report.md` |
| `just fresh` | `clean` + `scrape` |
| `just all` | `clean` + `scrape` + `analyze` |
| `just clean` | Remove all `data/run_*` directories |
| `just clean-all` | `clean` + remove `data/seen.db` (full reset) |
| `just test` | Run pytest inside the container |
| `just test-fast` | Run pytest against local Python (fast TDD loop) |

## Configuration — `config.yaml`

Bind-mounted at run time, so edits take effect without a rebuild.

```yaml
search:
  term: "engineering manager"
  locations: ["United States", "Canada"]
  sites: ["linkedin", "indeed", "glassdoor"]
  results_per_location: 10
  hours_old: 72

scrape:
  mode: "new"          # "new" filters jobs_new against seen.db; "all" treats every row as new

output:
  write_markdown: true  # mirror jobs.jsonl into md/<seniority>/<location>/

analyze:
  resume: "data/resumes/resume.md"
  embedding_model: "BAAI/bge-small-en-v1.5"
  coverage_threshold: 0.6
  kmeans_k_range: [4, 10]
  report_top_n_jobs: 5
  report_top_n_themes: 5
  report_top_n_phrases: 10

seniority_buckets:      # ordered; first regex match wins
  - { name: vp,             pattern: "\\bvp\\b|vice president" }
  - { name: head,           pattern: "head of" }
  - { name: director,       pattern: "director" }
  - { name: senior-manager, pattern: "senior|\\bsr\\.|principal|staff" }
  - { name: manager,        pattern: "manager|lead" }
```

## Outputs — `data/run_<timestamp>/`

| File | Contents |
| --- | --- |
| `jobs.jsonl` | Full scrape this run — the source of truth, analyze input |
| `jobs_new.jsonl` | Delta vs `seen.db` — postings not seen in prior runs |
| `gaps.csv` | Every JD sentence with its closest resume match + similarity (sorted weakest first) |
| `coverage.csv` | Per-job fit: % of JD sentences covered by your resume |
| `themes.csv` | Clustered JD themes, with how many jobs mention each and your resume's coverage |
| `report.md` | Actionable summary: best-fit jobs, leverage gaps, phrases to add |
| `md/` | Optional human-browseable view: `<seniority>/<location>/<job>.md` |

`data/seen.db` (SQLite) tracks every job URL across runs so re-runs don't
re-surface the same postings.

## Known limitations

- **LinkedIn rate-limits** unauthenticated scraping aggressively. Scraping
  multiple sites (`search.sites`) means one site getting blocked degrades
  gracefully instead of zeroing out the run. To push through a block, add
  `proxies=[...]` to the `scrape_jobs` call in `scraper.py`.
- `results_per_location` is a target, not a guarantee — actual counts vary.
