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

# 3. (optional) enable the LLM review pass — copy .env.example to .env
#    and put your OpenRouter key in it:
#      cp .env.example .env   &&   edit OPENROUTER_API_KEY=sk-or-...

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
  llm_review: true                 # LLM finishing pass (needs OPENROUTER_API_KEY)
  llm_model: "anthropic/claude-3.5-haiku"   # any OpenRouter model slug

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

## LLM review pass (optional)

`analyze` finishes with an optional LLM call (via [OpenRouter](https://openrouter.ai))
that curates the §3 phrase list (dropping company/location names and
boilerplate) and rewrites §2 theme representatives into concise skill labels.
It is gated two ways:

- `config.yaml::analyze.llm_review` must be `true`, **and**
- `OPENROUTER_API_KEY` must be set — put it in `.env` (loaded automatically by
  `just`; copy `.env.example` to start).

If either is missing — or the API call fails — `analyze` falls back to the
purely algorithmic output and notes which path ran in `report.md` §4. The
embedding/clustering stages always run locally; the LLM is only a finishing
pass. `analyze.llm_model` accepts any OpenRouter model slug (default
`anthropic/claude-3.5-haiku`); cost is roughly a fraction of a cent per run.

## Known limitations

- **LinkedIn rate-limits** unauthenticated scraping aggressively. Scraping
  multiple sites (`search.sites`) means one site getting blocked degrades
  gracefully instead of zeroing out the run. To push through a block, add
  `proxies=[...]` to the `scrape_jobs` call in `scraper.py`.
- `results_per_location` is a target, not a guarantee — actual counts vary.
