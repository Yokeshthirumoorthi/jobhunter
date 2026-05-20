> **Implementation note:** Phases 1 and 2 below are historical context only. The canonical, implementable design is **Phase 3** plus the **Phase 3.1 re-review resolutions** at the bottom. When in doubt, follow Phase 3.1.

# Scrape LinkedIn Engineering Manager jobs (US + Canada) via JobSpy in Docker

## Context
The `jobhunter` repo is currently empty (only `.gitignore`, `LICENSE`, `README.md`). The user wants a clean, containerized scraper that pulls LinkedIn postings for **Engineering Manager** roles in the **United States** and **Canada**, and writes the results to a CSV in `./data/`. Docker isolates Python deps and keeps the host clean. JobSpy (`python-jobspy`) is the right library — it standardizes LinkedIn results into a pandas DataFrame with one call.

User decisions:
- **Job age:** last 72 hours (`hours_old=72`)
- **Volume:** 50 results per country (US + Canada)
- **Cadence:** one-off `docker run`
- **Remote filter:** none (include remote, hybrid, onsite)

## Approach

A minimal three-file Python project containerized with a slim Python image. The scraper runs both country queries, concatenates the DataFrames, deduplicates by job URL, and writes a timestamped CSV to a bind-mounted `./data/` directory.

## Files to create

### `scraper.py`
Single-purpose script. Key logic:
- `from jobspy import scrape_jobs`
- Run `scrape_jobs` twice — once per country — because JobSpy's LinkedIn scraper takes a single `location` and `country_indeed` is for Indeed/Glassdoor, not LinkedIn. For LinkedIn we pass `location="United States"` then `location="Canada"`.
- Parameters per call:
  - `site_name=["linkedin"]`
  - `search_term="engineering manager"`
  - `location=<country>`
  - `results_wanted=50`
  - `hours_old=72`
  - `linkedin_fetch_description=True` (so the CSV has full descriptions)
- `pd.concat([...]).drop_duplicates(subset=["job_url"])`
- Output: `data/linkedin_engineering_manager_<UTC-timestamp>.csv`
- Print row count to stdout.

### `requirements.txt`
```
python-jobspy>=1.1.80
pandas>=2.2
```
(Pin loosely; JobSpy already depends on pandas, but listing it makes intent clear.)

### `Dockerfile`
- Base: `python:3.11-slim`
- `WORKDIR /app`
- Copy `requirements.txt`, `pip install --no-cache-dir -r requirements.txt`
- Copy `scraper.py`
- Create `/app/data` so the bind-mount has a target even without `-v`
- `ENTRYPOINT ["python", "scraper.py"]`

### `.dockerignore`
Exclude `.git`, `data/`, `__pycache__`, `.claude/`, `*.md`.

### `data/.gitkeep`
Empty file so the output dir exists in-repo; actual CSVs ignored.

### `.gitignore` update
Append `data/*.csv` (keep `.gitkeep` tracked).

### `README.md` update
Replace the stub with two commands:
```
docker build -t jobhunter .
docker run --rm -v "$(pwd)/data:/app/data" jobhunter
```

## Verification

1. `docker build -t jobhunter .` — completes without error.
2. `docker run --rm -v "$(pwd)/data:/app/data" jobhunter` — exits 0, prints row count (~80–100 after dedupe).
3. `ls data/` shows `linkedin_engineering_manager_<timestamp>.csv`.
4. `head -2 data/linkedin_engineering_manager_*.csv` — confirms LinkedIn rows with `title`, `company`, `location`, `job_url`, `description` columns and US/Canada locations present.
5. If LinkedIn rate-limits (common — returns 0 rows or HTTP 429), the script should still exit cleanly; user can re-run later or add a proxy. Note this as a known limitation in the README.

## Known risks
- LinkedIn aggressively rate-limits unauthenticated scraping. JobSpy supports `proxies=[...]` — leave as a one-line TODO in `scraper.py` for the user to add later if blocked.
- `results_wanted` is a target, not a guarantee; actual returns may be lower.

---

# Phase 2: Resume gap analysis via sentence embeddings + folder reorg

## Context
Phase 1 produces 20 EM job markdown files per run. The user's real goal is **tailoring their resume** to fit these postings, not building a generic keyword vocabulary. Raw n-gram frequency is the wrong tool — it tells you what the market says but ignores what *you* have. The right approach is **semantic gap analysis**: embed resume sentences and JD sentences in the same vector space, then compute cosine similarity to surface (a) gaps (JD content with no resume match), (b) per-job fit, (c) clustered themes across the market.

User decisions:
- **Resume format:** `resume.md` (plain markdown, gitignored)
- **Embeddings:** local `sentence-transformers/all-MiniLM-L6-v2` (free, CPU, ~90MB)
- **Outputs:** `gaps.csv`, `coverage.csv`, `themes.csv`
- **Folder reorg:** group scraped md files by seniority bucket → location

## Approach
Add a second script `analyze.py` that reads the latest run dir plus `resume.md`, encodes all sentences once, and writes three CSVs back into the run dir. Modify `scraper.py` to reorganize md files into a `<seniority>/<location>/` tree at the end of scraping. Keep one Docker image; switch entrypoint pattern so users can run either script.

## Folder layout after a run
```
data/run_<ts>/
  manager/
    united-states/<company>__<title>__<id>.md
    canada/...
  senior-manager/
    united-states/...
    canada/...
  director/
    united-states/...
    canada/...
  head/  vp/  other/   (only created if matches exist)
  gaps.csv
  coverage.csv
  themes.csv
```

**Seniority bucket rule** (lowercase title, first match wins):
`vp|vice president` → `vp`; `head of` → `head`; `director` → `director`;
`senior|sr.|principal|staff` → `senior-manager`; `manager|lead` → `manager`; else `other`.

**Location bucket:** slugify the `search_location` field already on each row → `united-states`, `canada`.

## Files to create / modify

### NEW `resume.md` (user-provided, gitignored)
Plain markdown. User pastes resume content. The script splits on blank lines and sentence terminators (`. ! ?`), strips markdown bullets/headers, drops sentences < 4 tokens.

### NEW `analyze.py`
1. Locate target run dir: arg `--run <path>` or auto-pick newest `data/run_*`.
2. Load `resume.md` → list of `resume_sentences`.
3. Walk run dir, parse each md file: YAML frontmatter (title, company, location, search_location, job_url) + description body. Split description into sentences.
4. Load `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`.
5. Encode resume sentences once; encode all JD sentences once (batched).
6. Compute cosine sims (sklearn `cosine_similarity`).
7. Write three CSVs into the run dir:
   - **`gaps.csv`** — one row per JD sentence. Columns: `jd_sentence, job_title, company, location, best_resume_match, similarity, job_url`. Sort ascending by similarity.
   - **`coverage.csv`** — one row per job. Columns: `job_title, company, location, n_sentences, mean_similarity, pct_covered_at_0.5, job_url`. Sort desc by `pct_covered_at_0.5`.
   - **`themes.csv`** — cluster all JD sentences with `sklearn.cluster.KMeans(n_clusters=8, n_init=10)`. Columns: `theme_id, representative, n_sentences, n_jobs, max_resume_similarity`. Sort desc by `n_jobs`. Low `max_resume_similarity` + high `n_jobs` = the most important gap to address.

### MODIFY `scraper.py`
After the existing md write loop, walk the just-written files and move them into `<seniority>/<location>/` subfolders. Add a `bucket_seniority(title: str) -> str` helper near `slugify`. Either write directly to the target path on first write, or `shutil.move` after.

### MODIFY `requirements.txt`
Add:
```
sentence-transformers>=2.5
scikit-learn>=1.3
```
(No HDBSCAN — keep image lean; KMeans with k=8 is fine for ~200–400 sentences.)

### MODIFY `Dockerfile`
- Pre-download the embedding model at build time so `docker run` is offline-safe:
  ```
  RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
  ```
- Copy both `scraper.py` and `analyze.py`.
- Switch to `ENTRYPOINT ["python"]` + `CMD ["scraper.py"]` so users can swap scripts: `docker run jobhunter analyze.py`.

### MODIFY `.gitignore`
Add `resume.md`.

### MODIFY `README.md`
Document the two-step flow:
```sh
docker build -t jobhunter .

# 1) put resume content in resume.md (plain markdown)

# 2) scrape jobs (writes md files into the seniority/location tree)
docker run --rm -v "$(pwd)/data:/app/data" jobhunter

# 3) analyze fit (writes gaps.csv, coverage.csv, themes.csv into the latest run dir)
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/resume.md:/app/resume.md:ro" \
  jobhunter analyze.py
```

## Critical files
- New: `/Users/om/Projects/jobhunter/analyze.py`
- New: `/Users/om/Projects/jobhunter/resume.md`
- Modify: `/Users/om/Projects/jobhunter/scraper.py` (add folder reorg + `bucket_seniority`)
- Modify: `/Users/om/Projects/jobhunter/Dockerfile` (deps + model preload + CMD)
- Modify: `/Users/om/Projects/jobhunter/requirements.txt`
- Modify: `/Users/om/Projects/jobhunter/.gitignore`
- Modify: `/Users/om/Projects/jobhunter/README.md`

## Reused code
- `slugify()` in `scraper.py` → reused for location folder names.
- YAML frontmatter format from `scraper.py:write_job_md` → `analyze.py` parses the same fields.
- `pandas` already in requirements → reused for CSV writing.

## Verification
1. `docker build -t jobhunter .` — succeeds (slower first build; model download ~90MB).
2. Create `resume.md` with real content.
3. `docker run --rm -v "$(pwd)/data:/app/data" jobhunter` — produces `data/run_<ts>/<bucket>/<location>/*.md` layout.
4. `docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/resume.md:/app/resume.md:ro" jobhunter analyze.py` — exits 0, writes three CSVs in the run dir.
5. Spot-check `gaps.csv`: lowest-similarity rows = JD sentences absent from the resume (skills, responsibilities).
6. Spot-check `coverage.csv`: roles matching your background rank near the top.
7. Spot-check `themes.csv`: themes with high `n_jobs` + low `max_resume_similarity` = highest-value resume gaps.

## Known risks
- Image grows ~500MB (sentence-transformers + torch CPU). Acceptable for personal use.
- Markdown sentence splitting is heuristic; a few odd splits won't materially affect aggregate scores.
- KMeans needs `k` upfront; 8 is fine for ~20 JDs. Exposed as a constant for tuning.
- Cosine-sim threshold (0.5 for "covered") is heuristic; exposed as a constant.

---

# Phase 2 — Refinements: YAML config, justfile, resumes folder, clean step

## Context
Before implementing Phase 2, the user wants the project to be configuration-driven and ergonomic to run:
- **YAML config** at the repo root holds all search parameters (no more editing Python constants).
- **`justfile`** wraps the docker commands so day-to-day use is `just scrape`, `just analyze`, `just clean`.
- **Resumes live inside `data/`** at `data/resumes/<name>.md` (plural — leaves room for multiple resume variants later).
- **Clean step** wipes prior runs before a fresh scrape so the run dir is the single source of truth.

These supersede the equivalent decisions in Phase 2 above.

## New / changed files

### NEW `config.yaml` (repo root, committed)
Holds everything currently hardcoded in `scraper.py` + a few analyze tunables:
```yaml
search:
  term: "engineering manager"
  locations:
    - "United States"
    - "Canada"
  results_per_location: 10
  hours_old: 72
  site: linkedin

analyze:
  resume: "data/resumes/resume.md"   # path inside the container
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  kmeans_clusters: 8
  coverage_threshold: 0.5            # sim >= this counts as "covered"

seniority_buckets:                   # ordered; first regex match wins
  - { name: vp,              pattern: "\\bvp\\b|vice president" }
  - { name: head,            pattern: "head of" }
  - { name: director,        pattern: "director" }
  - { name: senior-manager,  pattern: "senior|\\bsr\\.|principal|staff" }
  - { name: manager,         pattern: "manager|lead" }
```
Loaded with PyYAML in both scripts. Anything not present falls back to a sane default in code.

### NEW `justfile` (repo root)
```just
default: help

help:
    @just --list

build:
    docker build -t jobhunter .

clean:
    rm -rf data/run_*

scrape: build
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      jobhunter scraper.py

analyze: build
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      jobhunter analyze.py

# clean prior runs and scrape fresh
fresh: clean scrape

# full pipeline: clean -> scrape -> analyze
all: clean scrape analyze
```
(`just` is preinstalled on the user's mac; no install step needed. If not, README notes `brew install just`.)

### NEW `data/resumes/` folder
- `data/resumes/.gitkeep` (committed)
- `data/resumes/resume.md` (user-provided, gitignored)
- Path is configurable via `config.yaml::analyze.resume`. Supports future variants like `data/resumes/resume-staff-eng.md` by changing the config.

### MODIFY `scraper.py`
- Load `config.yaml` at startup; replace the module-level constants. Falls back to defaults if a key is missing.
- Seniority bucket function reads regex list from config instead of hard-coding.
- All other Phase 2 logic (folder reorg into `<seniority>/<location>/`) unchanged.

### MODIFY `analyze.py`
- Load `config.yaml`; read embedding model, k, threshold, and resume path from it.
- Resume default path: `data/resumes/resume.md` (inside the container).

### MODIFY `Dockerfile`
- Add `pyyaml` to requirements.
- Don't `COPY config.yaml` — it's bind-mounted at run time so edits don't need a rebuild.
- Keep `ENTRYPOINT ["python"]` / `CMD ["scraper.py"]`.

### MODIFY `requirements.txt`
Add `pyyaml>=6`.

### MODIFY `.gitignore`
- Add `data/resumes/*.md` (keep `data/resumes/.gitkeep` tracked).
- Keep existing `data/run_*/` ignore.

### MODIFY `README.md`
Replace `docker run ...` instructions with the `just` recipes:
```sh
brew install just      # one-time, if missing
just build             # build the image
# put your resume at data/resumes/resume.md
just scrape            # scrape jobs into data/run_<ts>/...
just analyze           # write gaps.csv, coverage.csv, themes.csv into the latest run
just fresh             # wipe old runs + scrape
just all               # wipe + scrape + analyze
just clean             # remove all data/run_* dirs
```

## One-time cleanup before implementation starts
- Delete the existing run dir: `rm -rf data/run_20260519T080602Z` (the user can do this, or `just clean` will after the justfile lands).

## Updated critical-files list
- New: `/Users/om/Projects/jobhunter/config.yaml`
- New: `/Users/om/Projects/jobhunter/justfile`
- New: `/Users/om/Projects/jobhunter/data/resumes/.gitkeep`
- New (user-provided): `/Users/om/Projects/jobhunter/data/resumes/resume.md`
- New: `/Users/om/Projects/jobhunter/analyze.py`
- Modify: `/Users/om/Projects/jobhunter/scraper.py` (yaml loader + seniority reorg)
- Modify: `/Users/om/Projects/jobhunter/Dockerfile` (pyyaml, model preload, CMD)
- Modify: `/Users/om/Projects/jobhunter/requirements.txt`
- Modify: `/Users/om/Projects/jobhunter/.gitignore`
- Modify: `/Users/om/Projects/jobhunter/README.md`

## Updated verification
1. `just build` succeeds.
2. `just clean` removes any prior `data/run_*` dirs.
3. Drop a real resume at `data/resumes/resume.md`.
4. `just scrape` produces `data/run_<ts>/<bucket>/<location>/*.md` honoring the bucket regexes from `config.yaml`.
5. Edit `config.yaml` (e.g. change `results_per_location` to 5) and re-run `just scrape` — no rebuild needed, change takes effect.
6. `just analyze` writes `gaps.csv`, `coverage.csv`, `themes.csv` in the latest run dir.
7. `just all` runs the full pipeline end-to-end.

## On the "why does the folder look empty" observation
The Phase-1 run dir (`data/run_20260519T080602Z/`) currently holds 20 md files at the top level. With the Phase-2 reorg, the *top level* of each new run dir will look sparse — just `manager/`, `senior-manager/`, `director/`, etc. plus three CSVs. Open a subfolder to see the md files. No bug; just nesting.

---

# Phase 3 — Architect-reviewed final design (supersedes the above)

## Context
An external architect review surfaced four structural issues with the earlier plan and several smaller tunes. All but one are accepted as-is. This section is the **canonical design**; conflicts with earlier sections resolve in favor of this one.

## Accepted pushbacks

### 1. JSONL as source of truth; markdown as optional view
- **Truth:** `data/run_<ts>/jobs.jsonl` — one JSON object per job with all structured fields (title, company, location, search_location, site, job_url, description, salary, posted_at, etc.).
- **View:** `data/run_<ts>/md/<seniority>/<location>/<file>.md` — only written if `config.yaml::output.write_markdown: true`. Useful for grepping/browsing; never read by downstream code.
- `analyze.py` reads **only** `jobs.jsonl`. Resolves the Phase-1/Phase-2 inconsistency.

### 2. Multi-site scraping
- `config.yaml::search.sites: [linkedin, indeed, glassdoor]` (list, not scalar).
- Single `scrape_jobs(site_name=sites, ...)` call per location — JobSpy handles concurrency.
- Dedupe on `job_url` after concat, same as before.
- LinkedIn rate-limit on a single site no longer zeroes out the run.

### 3. Cross-run state in SQLite
- `data/seen.db` with one table:
  ```sql
  CREATE TABLE seen_jobs (
    job_url      TEXT PRIMARY KEY,
    first_seen   TEXT NOT NULL,    -- ISO8601 UTC
    last_seen    TEXT NOT NULL,
    last_run_id  TEXT NOT NULL,    -- the run_<ts> dir name
    title        TEXT,
    company      TEXT,
    site         TEXT
  );
  ```
- `scraper.py` flow:
  1. Scrape into a DataFrame.
  2. `UPSERT` every row into `seen_jobs` (updating `last_seen` + `last_run_id`).
  3. Filter the DataFrame to "new this run" = rows whose `first_seen == last_seen` (i.e., inserted, not updated).
  4. Write `jobs.jsonl` for the **new** subset; write `jobs_all.jsonl` for the full scraped subset (so analyze can choose).
- Config: `scrape.mode: "new" | "all"` (default `"new"`); CLI `--force` overrides to `"all"`.

### 4. `report.md` — the actionable deliverable
`analyze.py` writes `data/run_<ts>/report.md` with these sections:
1. **Best-fit jobs** — top 5 rows from `coverage.csv` (highest `pct_covered_at_threshold`), as a table with title/company/location/score/link.
2. **Highest-leverage themes you don't cover** — top 5 rows from `themes.csv` ranked by `n_jobs × (1 - max_resume_similarity)`, with the representative sentence and an example JD sentence from the cluster.
3. **Top 10 phrases to consider adding** — n-gram extraction (RAKE or YAKE) restricted to high-gap clusters from §2, deduplicated against resume tokens.
4. **Run metadata** — sites scraped, locations, counts (new vs total seen), config snapshot.

CSVs remain for drill-down.

### Smaller tunes — all accepted
- **Sentence splitting:** `nltk.sent_tokenize` + extra split on bare newlines inside markdown bullets. Add `nltk` to requirements; pre-download `punkt_tab` in Dockerfile alongside the embedding model.
- **Coverage threshold:** default `0.6` (was `0.5`); still configurable.
- **KMeans `k`:** sweep `k=4..10` and pick by silhouette score. Falls back to `k=6` if silhouette is degenerate.
- **Embedding model:** `BAAI/bge-small-en-v1.5` (was `all-MiniLM-L6-v2`). Same size class, better STS/retrieval. Config-driven so swappable.
- **Seniority bucket tests:** add `tests/test_seniority.py` with pytest cases for: plain "Manager", "Senior Engineering Manager" → `senior-manager` (intentional — first match wins on `senior`), "Director of Engineering", "VP Engineering", "Head of Platform", and ambiguous "Lead Engineer". Run via `just test` (new recipe).
- **Drop folder layout as truth:** `<seniority>/<location>/` is purely the optional markdown view. Source-of-truth queries hit `jobs.jsonl` or `seen.db`.

## One pushback rejected
**Architect said:** drop `data/resumes/` plural — YAGNI, you only have one resume.
**Decision:** keep `data/resumes/resume.md`. The user explicitly asked for it last turn, and the cost (one extra directory) is trivial. The path is config-driven (`analyze.resume`), so adding `resume-staff-eng.md` later is free.

## Final file layout
```
jobhunter/
├── config.yaml              # all tunables; bind-mounted, no rebuild on edit
├── justfile                 # build / scrape / analyze / fresh / all / clean / test
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── .gitignore
├── README.md
├── PLAN.md                  # this file (project copy)
├── scraper.py               # multi-site scrape -> seen.db upsert -> jobs.jsonl
├── analyze.py               # jsonl + resume -> gaps/coverage/themes csv + report.md
├── tests/
│   └── test_seniority.py
└── data/
    ├── .gitkeep
    ├── seen.db              # cross-run state (gitignored)
    ├── resumes/
    │   ├── .gitkeep
    │   └── resume.md        # user-provided, gitignored
    └── run_<ts>/
        ├── jobs.jsonl       # truth — new this run
        ├── jobs_all.jsonl   # truth — full scrape including previously seen
        ├── gaps.csv
        ├── coverage.csv
        ├── themes.csv
        ├── report.md        # the actionable deliverable
        └── md/              # optional view, only if config.output.write_markdown
            ├── manager/
            │   ├── united-states/...
            │   └── canada/...
            ├── senior-manager/...
            ├── director/...
            └── other/...
```

## Final `config.yaml`
```yaml
search:
  term: "engineering manager"
  locations: ["United States", "Canada"]
  sites: ["linkedin", "indeed", "glassdoor"]
  results_per_location: 10
  hours_old: 72

scrape:
  mode: "new"        # "new" filters against seen.db; "all" includes previously seen

output:
  write_markdown: true   # mirror jobs.jsonl into md/<seniority>/<location>/

analyze:
  resume: "data/resumes/resume.md"
  embedding_model: "BAAI/bge-small-en-v1.5"
  coverage_threshold: 0.6
  kmeans_k_range: [4, 10]   # silhouette sweep
  report_top_n_jobs: 5
  report_top_n_themes: 5
  report_top_n_phrases: 10

seniority_buckets:
  - { name: vp,             pattern: "\\bvp\\b|vice president" }
  - { name: head,           pattern: "head of" }
  - { name: director,       pattern: "director" }
  - { name: senior-manager, pattern: "senior|\\bsr\\.|principal|staff" }
  - { name: manager,        pattern: "manager|lead" }
```

## Final `justfile`
```just
default: help

help:
    @just --list

build:
    docker build -t jobhunter .

clean:
    rm -rf data/run_*

clean-all: clean
    rm -f data/seen.db

scrape: build
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      jobhunter scraper.py

analyze: build
    docker run --rm \
      -v "$(pwd)/data:/app/data" \
      -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
      jobhunter analyze.py

fresh: clean scrape

all: clean scrape analyze

test: build
    docker run --rm jobhunter -m pytest tests/ -q
```

## Updated requirements.txt
```
python-jobspy>=1.1.80
pandas>=2.2
pyyaml>=6
sentence-transformers>=2.5
scikit-learn>=1.3
nltk>=3.8
yake>=0.4              # for §3 of report.md (phrases)
pytest>=8              # tests only; could move to a dev extra later
```

## Updated Dockerfile sketch
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
RUN python -c "import nltk; nltk.download('punkt_tab', quiet=True)"
COPY scraper.py analyze.py ./
COPY tests/ ./tests/
RUN mkdir -p /app/data
ENTRYPOINT ["python"]
CMD ["scraper.py"]
```

## Critical files (final)
- New: `/Users/om/Projects/jobhunter/config.yaml`
- New: `/Users/om/Projects/jobhunter/justfile`
- New: `/Users/om/Projects/jobhunter/analyze.py`
- New: `/Users/om/Projects/jobhunter/tests/test_seniority.py`
- New: `/Users/om/Projects/jobhunter/data/resumes/.gitkeep`
- New (user-provided): `/Users/om/Projects/jobhunter/data/resumes/resume.md`
- Modify: `/Users/om/Projects/jobhunter/scraper.py` — yaml config, multi-site, seen.db upsert, jsonl write, optional md view
- Modify: `/Users/om/Projects/jobhunter/Dockerfile` — add nltk + bge model preload, copy tests
- Modify: `/Users/om/Projects/jobhunter/requirements.txt`
- Modify: `/Users/om/Projects/jobhunter/.gitignore` — add `data/seen.db`, `data/resumes/*.md`
- Modify: `/Users/om/Projects/jobhunter/README.md` — new just-based flow

## Verification (final)
1. `just build` succeeds; image preloads bge model and nltk punkt.
2. `just test` passes seniority-bucket cases.
3. `just clean-all` removes prior run dirs and `seen.db` (fresh slate).
4. Drop `data/resumes/resume.md`.
5. `just scrape` (first run): `seen.db` populated; `jobs.jsonl` ≈ `jobs_all.jsonl`; `md/<seniority>/<location>/` populated.
6. `just scrape` (second run, no changes): `jobs.jsonl` is small (only truly new postings); `jobs_all.jsonl` matches first run. Proves dedup works.
7. `just analyze` writes `gaps.csv`, `coverage.csv`, `themes.csv`, `report.md` in the latest run dir.
8. Spot-check `report.md`: §1 lists 5 best-fit jobs with links; §2 calls out themes you genuinely don't cover; §3 has 10 concrete phrases worth adding.
9. Edit `config.yaml::search.sites` → re-run `just scrape` → no rebuild needed; new site appears in results.

## Open questions for the user (none blocking)
- Want `just report` as a thin alias for `just analyze` since the report is the headline output? **Resolved in 3.1: no.**
- Should `coverage.csv` rank by `pct_covered_at_threshold` or by `mean_similarity`? **Resolved in 3.1: `pct_covered_at_threshold`.**

---

# Phase 3.1 — Post-re-review resolutions (final, authoritative)

This section pins down the five remaining concerns and minor items from the second architect review. It supersedes earlier phases on every point of conflict.

## Resolutions

### R1. `analyze.py` source = full scrape of the current run
- Reads `data/run_<ts>/jobs.jsonl` (renamed; see R6).
- That file contains the **complete** scrape from this run, including jobs previously seen in earlier runs. Market signal, not novelty signal.
- `jobs_new.jsonl` exists for human inspection ("what's new this week") but is **not** an analyze input.
- Future rolling-corpus mode (`--corpus N` to union the last N runs) is explicitly out of scope; revisit after the 3rd weekly run if needed.

### R2. Safer "new this run" detection (snapshot, not timestamp equality)
Replace the prior rule. Implementation:
```python
existing_urls = {row[0] for row in con.execute("SELECT job_url FROM seen_jobs")}
df_new = df[~df["job_url"].isin(existing_urls)].copy()
# then upsert ALL df rows into seen_jobs (updating last_seen + last_run_id)
# write data/run_<ts>/jobs.jsonl      from df       (full scrape)
# write data/run_<ts>/jobs_new.jsonl  from df_new   (delta)
```
Snapshot is taken **before** any writes to `seen_jobs`. Eliminates the timestamp-equality race.

### R3. `scrape.mode` is config-only; no CLI override
- Config key: `scrape.mode: "new" | "all"` (default `"new"`).
- When `mode: "all"`, the seen.db filter is bypassed for the markdown/jsonl write decisions but the upsert still happens (keeps cross-run state honest).
- The `--force` CLI flag is dropped. One source of truth = `config.yaml`.

### R4. Silhouette sweep small-N guard
```python
k_min, k_max_cfg = config["analyze"]["kmeans_k_range"]
n = len(jd_sentences)
k_max = min(k_max_cfg, max(k_min, n // 3))
if n < 2 * k_min:
    chosen_k = max(2, n // 2)   # too few sentences to meaningfully cluster
else:
    chosen_k = best_silhouette(jd_embeddings, range(k_min, k_max + 1))
```
Prevents crashes on partially-blocked runs (e.g., LinkedIn returns 3 short JDs).

### R5. Phase 1/2 demoted (already applied as a banner at the top of this file)
- Banner at line 1 directs implementers to Phase 3 + 3.1 only.
- Phases 1 and 2 remain in the file as appendix-grade history (no deletion — useful diff/audit trail of the design's evolution).

### R6. Rename for clarity
- `jobs_all.jsonl` → **`jobs.jsonl`** (the full set — natural reading).
- `jobs.jsonl` (the delta) → **`jobs_new.jsonl`**.
- All references in scraper.py, analyze.py, report.md generator, and verification steps use the new names.

### R7. `just test-fast` for local TDD
```just
test-fast:
    pytest tests/ -q
```
- Runs against the host Python (assumes `pip install -r requirements.txt` locally; if user doesn't want a local venv they can stick to `just test`).
- Document in README: "use `just test-fast` while iterating on regex; `just test` for the final container-truth check."

### R8. YAKE phrase dedup in report §3
Build a stoplist before extracting phrases:
```python
stop_phrases = set(resume_tokens)
                | set(phrase_tokens_from_section1_jobs)
                | set(phrase_tokens_from_section2_themes)
phrases = [p for p in yake_candidates if not tokens(p) <= stop_phrases]
```
Prevents §3 from echoing terms already shown in §1 (best-fit jobs) and §2 (themes).

## Resolved file layout (delta from Phase 3)
```
data/run_<ts>/
├── jobs.jsonl          # FULL scrape this run (analyze input)
├── jobs_new.jsonl      # DELTA vs seen.db (human inspection only)
├── gaps.csv
├── coverage.csv
├── themes.csv
├── report.md
└── md/                 # optional view, if config.output.write_markdown
    └── <seniority>/<location>/...
```

## Resolved `config.yaml` (delta)
- Drop any CLI-mode mention from docstrings.
- Add `kmeans_k_range: [4, 10]` (already present); honor it via R4's clamp.
- No new keys required.

## Resolved `justfile` (delta)
Add one recipe:
```just
test-fast:
    pytest tests/ -q
```
Update `help` to surface it.

## Resolved verification (delta)
- Step 5 (first run): assert both `jobs.jsonl` and `jobs_new.jsonl` exist and are equal in row count.
- Step 6 (second run, no new postings): assert `jobs.jsonl` row count ≈ first run, while `jobs_new.jsonl` is empty or very small.
- New step: `just test-fast` passes the same seniority cases locally (skip in CI if no local Python).
- New step: simulate a partial-block by editing `jobs.jsonl` down to 5 sentences worth of descriptions, re-run analyze — must not crash on KMeans.

## Architect's ambiguities — answered
1. **analyze source:** `jobs.jsonl` (full this run) — R1.
2. **report.md §1 "Best-fit jobs":** scored over the same `jobs.jsonl` (full this run). Consistent with R1.
3. **scrape.mode config vs CLI:** config only — R3.
4. **`just report` alias:** no. `just analyze` already produces `report.md`; the alias would just hide the data outputs.
5. **`coverage.csv` ranking:** `pct_covered_at_threshold` desc, with `mean_similarity` desc as a tiebreaker.

## Status
The plan is implementation-ready. No further architectural decisions outstanding.
