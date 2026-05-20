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

# 2. (optional) edit config/base.yaml, or add a profile in config/

# 3. (optional) enable the LLM review pass — copy .env.example to .env
#    and put your OpenRouter key in it:
#      cp .env.example .env   &&   edit OPENROUTER_API_KEY=sk-or-...

just build                          # build the Docker image
just scrape ai_engineer_manager     # scrape jobs into data/run_<timestamp>/
just analyze ai_engineer_manager    # write gap analysis into the latest run dir
```

Every run takes a **profile** (a file in `config/`). Or run the whole pipeline
at once:

```sh
just all ai_engineer_manager        # clean + scrape + analyze
```

## Recipes

| Recipe | What it does |
| --- | --- |
| `just build` | Build the `jobhunter` Docker image |
| `just scrape <profile>` | Scrape jobs → `data/run_<ts>/jobs.jsonl` (+ markdown view) |
| `just analyze <profile>` | Resume gap analysis → `gaps.csv`, `coverage.csv`, `themes.csv`, `report.md` |
| `just fresh <profile>` | `clean` + `scrape` |
| `just all <profile>` | `clean` + `scrape` + `analyze` |
| `just clean` | Remove all `data/run_*` directories |
| `just clean-all` | `clean` + remove `data/seen.db` (full reset) |
| `just test` | Run pytest inside the container |
| `just test-fast` | Run pytest against local Python (fast TDD loop) |

## Configuration — `config/`

The `config/` folder is bind-mounted at run time, so edits take effect without
a rebuild. It is **layered**:

- `config/base.yaml` — shared defaults: sites, locations, thresholds,
  `seniority_buckets`, `boilerplate_patterns`, the embedding/LLM settings, …
- `config/<profile>.yaml` — a small per-role override file, e.g.
  `ai_engineer_manager.yaml` or `applied_ai_engineer.yaml`.

Each run **requires a profile** (`just scrape <profile>` →
`scraper.py --profile <profile>`). The loader deep-merges `<profile>.yaml` on
top of `base.yaml`: nested maps merge, scalars and lists are replaced. The
merged result is strictly validated — a missing, unknown, or wrong-typed key
aborts the run with a `config error: …` message. There are **no fallback
defaults**; `base.yaml` plus the profile must together supply every key.

A profile typically just sets the search term:

```yaml
# config/ai_engineer_manager.yaml
search:
  term: "ai engineering manager"
```

…but it may override any `base.yaml` key — e.g. a role-specific resume:

```yaml
search:
  term: "applied ai engineer"
analyze:
  resume: "data/resumes/resume-applied-ai-engineer.md"
```

Add a new target role by dropping another file into `config/` and running
`just scrape <new-profile>`.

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

- `analyze.llm_review` (in `config/base.yaml` or your profile) must be `true`, **and**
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
