"""Resume gap analysis.

Reads a scrape run's jobs.jsonl + the user's resume, embeds every sentence with
a local sentence-transformer, and writes gaps.csv / coverage.csv / themes.csv /
report.md into the run directory.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path("/app/config.yaml")
DATA_DIR = Path("/app/data")
APP_ROOT = Path("/app")

# JD boilerplate — EEO / legal / benefits lines that pollute theme clustering.
# Case-insensitive regex; a match drops the sentence from theme/report analysis.
DEFAULT_BOILERPLATE = [
    r"reasonable accommodation",
    r"equal[\s-]opportunity",
    r"\be-?verify\b",
    r"without regard to (race|sex|gender|religion|age|national)",
    r"protected veteran",
    r"disability status",
    r"sponsorship",
    r"work authorization",
    r"visa (status|sponsor)",
    r"background check",
    r"drug (screen|test)",
    r"(compensation|salary|pay) range",
    r"base (pay|salary)",
    r"benefits (include|package)",
    r"comprehensive benefits",
    r"we are an? .*employer",
    r"applicants? will receive consideration",
    r"click (here )?to apply",
]

DEFAULTS = {
    "analyze": {
        "resume": "data/resumes/resume.md",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "coverage_threshold": 0.6,
        "kmeans_k_range": [4, 10],
        "report_top_n_jobs": 5,
        "report_top_n_themes": 5,
        "report_top_n_phrases": 10,
        "boilerplate_patterns": DEFAULT_BOILERPLATE,
        "llm_review": False,
        "llm_model": "anthropic/claude-3.5-haiku",
    },
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

MIN_SENTENCE_TOKENS = 4

# Sentences ending on a function word are split artifacts ("We are looking for an").
_DANGLING_TAIL = re.compile(
    r"\b(a|an|the|and|or|of|to|with|for|in|on|at|as|by|is|are|we)\s*$"
)


# --------------------------------------------------------------------------- IO

def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        return {"analyze": dict(DEFAULTS["analyze"])}
    with path.open() as f:
        loaded = yaml.safe_load(f) or {}
    cfg = dict(loaded)
    cfg["analyze"] = {**DEFAULTS["analyze"], **(loaded.get("analyze") or {})}
    return cfg


def find_run_dir(arg_run: str | None) -> Path | None:
    if arg_run:
        p = Path(arg_run)
        return p if p.is_absolute() else (DATA_DIR / p)
    runs = sorted(DATA_DIR.glob("run_*"))
    return runs[-1] if runs else None


def read_jobs(run_dir: Path) -> list[dict]:
    path = run_dir / "jobs.jsonl"
    if not path.exists():
        return []
    jobs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                jobs.append(json.loads(line))
    return jobs


def read_resume(resume_cfg: str) -> str:
    p = Path(resume_cfg)
    if not p.is_absolute():
        p = APP_ROOT / p
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")


# ------------------------------------------------------------------ sentences

_BULLET_PREFIX = re.compile(r"^[\s>#*\-•–—\d.)]+")


def split_sentences(text: str) -> list[str]:
    """Split on newlines (markdown bullets) then nltk-tokenize each line."""
    import nltk

    out: list[str] = []
    for raw_line in (text or "").splitlines():
        line = _BULLET_PREFIX.sub("", raw_line).strip()
        if not line:
            continue
        for sent in nltk.sent_tokenize(line):
            sent = sent.strip()
            if len(sent.split()) >= MIN_SENTENCE_TOKENS:
                out.append(sent)
    return out


def build_jd_sentences(jobs: list[dict]) -> tuple[list[str], list[int]]:
    """Returns (sentences, job_index_per_sentence)."""
    sentences: list[str] = []
    job_idx: list[int] = []
    for i, job in enumerate(jobs):
        for sent in split_sentences(job.get("description") or ""):
            sentences.append(sent)
            job_idx.append(i)
    return sentences, job_idx


def is_boilerplate(sentence: str, patterns: list[str]) -> bool:
    """True for EEO/legal/benefits lines and dangling split fragments."""
    s = sentence.lower().strip()
    if _DANGLING_TAIL.search(s):
        return True
    return any(re.search(p, s) for p in patterns)


# ------------------------------------------------------------------ embedding

def load_model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def encode(model, sentences: list[str]) -> np.ndarray:
    dim = model.get_sentence_embedding_dimension()
    if not sentences:
        return np.zeros((0, dim), dtype=np.float32)
    return np.asarray(
        model.encode(
            sentences,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )


# --------------------------------------------------------------------- output

def write_gaps_csv(
    path: Path,
    jd_sentences: list[str],
    job_idx: list[int],
    jobs: list[dict],
    resume_sentences: list[str],
    sim: np.ndarray,
) -> None:
    best = sim.max(axis=1) if sim.size else np.zeros(len(jd_sentences))
    best_idx = sim.argmax(axis=1) if sim.size else np.zeros(len(jd_sentences), dtype=int)
    rows = []
    for i, sent in enumerate(jd_sentences):
        job = jobs[job_idx[i]]
        rows.append(
            {
                "jd_sentence": sent,
                "job_title": job.get("title", ""),
                "company": job.get("company", ""),
                "location": job.get("search_location", job.get("location", "")),
                "best_resume_match": resume_sentences[best_idx[i]] if resume_sentences else "",
                "similarity": round(float(best[i]), 4),
                "job_url": job.get("job_url", ""),
            }
        )
    rows.sort(key=lambda r: r["similarity"])
    _write_csv(path, rows, ["jd_sentence", "job_title", "company", "location",
                            "best_resume_match", "similarity", "job_url"])


def write_coverage_csv(
    path: Path,
    job_idx: list[int],
    jobs: list[dict],
    sim: np.ndarray,
    threshold: float,
) -> list[dict]:
    best = sim.max(axis=1) if sim.size else np.zeros(len(job_idx))
    per_job: dict[int, list[float]] = defaultdict(list)
    for i, ji in enumerate(job_idx):
        per_job[ji].append(float(best[i]))

    rows = []
    for ji, job in enumerate(jobs):
        sims = per_job.get(ji, [])
        n = len(sims)
        mean_sim = round(sum(sims) / n, 4) if n else 0.0
        pct = round(sum(1 for s in sims if s >= threshold) / n, 4) if n else 0.0
        rows.append(
            {
                "job_title": job.get("title", ""),
                "company": job.get("company", ""),
                "location": job.get("search_location", job.get("location", "")),
                "n_sentences": n,
                "mean_similarity": mean_sim,
                "pct_covered_at_threshold": pct,
                "job_url": job.get("job_url", ""),
            }
        )
    rows.sort(key=lambda r: (r["pct_covered_at_threshold"], r["mean_similarity"]), reverse=True)
    _write_csv(path, rows, ["job_title", "company", "location", "n_sentences",
                            "mean_similarity", "pct_covered_at_threshold", "job_url"])
    return rows


def choose_k(n: int, k_range: list[int]) -> int:
    k_min, k_max_cfg = k_range[0], k_range[1]
    k_max = min(k_max_cfg, max(k_min, n // 3))
    if n < 2 * k_min:
        return max(2, n // 2)
    return -1 if k_max < k_min else k_max  # sentinel: caller sweeps k_min..k_max


THEME_FIELDS = ["theme_id", "label", "representative", "n_sentences",
                "n_jobs", "max_resume_similarity"]


def compute_themes(
    jd_sentences: list[str],
    job_idx: list[int],
    jobs: list[dict],
    jd_emb: np.ndarray,
    sim: np.ndarray,
    k_range: list[int],
) -> list[dict]:
    """Cluster JD sentences into themes. Returns rows with a `_members` index list."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(jd_sentences)
    if n < 2:
        return []

    k_min = k_range[0]
    k_max = min(k_range[1], max(k_min, n // 3))
    if n < 2 * k_min:
        chosen_k = max(2, n // 2)
    else:
        chosen_k, best_score = k_min, -1.0
        for k in range(k_min, min(k_max, n - 1) + 1):
            labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(jd_emb)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(jd_emb, labels)
            if score > best_score:
                chosen_k, best_score = k, score
    chosen_k = max(2, min(chosen_k, n - 1))

    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42).fit(jd_emb)
    labels = km.labels_
    best_resume = sim.max(axis=1) if sim.size else np.zeros(n)

    rows = []
    for cid in range(chosen_k):
        members = np.where(labels == cid)[0]
        if len(members) == 0:
            continue
        centroid = km.cluster_centers_[cid]
        rep_local = members[np.argmax(jd_emb[members] @ centroid)]
        n_jobs = len({jobs[job_idx[m]].get("job_url", "") for m in members})
        rows.append(
            {
                "theme_id": cid,
                "label": "",
                "representative": jd_sentences[rep_local],
                "n_sentences": len(members),
                "n_jobs": n_jobs,
                "max_resume_similarity": round(float(best_resume[members].max()), 4),
                "_members": members.tolist(),
            }
        )
    rows.sort(key=lambda r: r["n_jobs"], reverse=True)
    return rows


def write_themes_csv(path: Path, theme_rows: list[dict]) -> None:
    _write_csv(
        path,
        [{k: r.get(k, "") for k in THEME_FIELDS} for r in theme_rows],
        THEME_FIELDS,
    )


def rank_themes(theme_rows: list[dict], top_n: int) -> list[dict]:
    """Highest-leverage first: many jobs mention it, resume covers it poorly."""
    ranked = sorted(
        theme_rows,
        key=lambda r: r["n_jobs"] * (1.0 - r["max_resume_similarity"]),
        reverse=True,
    )
    return ranked[:top_n]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


_GENERIC_TOKENS = {
    "experience", "role", "team", "teams", "work", "year", "years", "skill",
    "skills", "ability", "strong", "related", "duties", "project", "projects",
    "knowledge", "good", "excellent", "required", "preferred", "plus",
}


def phrase_candidates(text: str, pool_size: int = 40) -> list[str]:
    """Raw multi-word YAKE candidates — the pool the LLM reviewer curates from."""
    import yake

    extractor = yake.KeywordExtractor(n=3, top=pool_size)
    out: list[str] = []
    seen: set[str] = set()
    for phrase, _score in sorted(extractor.extract_keywords(text), key=lambda x: x[1]):
        if len(phrase.split()) < 2 or phrase.lower() in seen:
            continue
        out.append(phrase)
        seen.add(phrase.lower())
    return out


def extract_phrases(text: str, top_n: int, stop_tokens: set[str]) -> list[str]:
    """Algorithmic fallback: multi-word domain phrases; singles and generics dropped."""
    out: list[str] = []
    seen: set[str] = set()
    for phrase in phrase_candidates(text, pool_size=max(top_n * 8, 40)):
        toks = _tokens(phrase)
        if not toks or phrase.lower() in seen:
            continue
        if toks <= stop_tokens or toks <= _GENERIC_TOKENS:
            continue
        out.append(phrase)
        seen.add(phrase.lower())
        if len(out) >= top_n:
            break
    return out


def llm_enabled(analyze_cfg: dict) -> bool:
    return bool(analyze_cfg.get("llm_review")) and bool(os.environ.get("OPENROUTER_API_KEY"))


def llm_review(
    candidates: list[str],
    theme_inputs: list[dict],
    context: dict,
    model: str,
) -> dict | None:
    """One OpenRouter call: curate phrases + label themes. Returns None on any failure."""
    try:
        from openai import OpenAI
    except ImportError:
        print("LLM review enabled but `openai` not installed; "
              "using algorithmic output.", file=sys.stderr)
        return None

    themes_block = "\n".join(
        f"- Theme {t['id']}: {t['representative']}"
        + "".join(f"\n    e.g. {ex}" for ex in t.get("examples", []))
        for t in theme_inputs
    )
    candidates_block = "\n".join(f"- {c}" for c in candidates) or "(none)"
    prompt = (
        f"You are reviewing keyword phrases and theme summaries extracted from "
        f"{context['n_jobs']} \"{context['search_term']}\" job descriptions. The goal "
        f"is to help a candidate tailor their resume to this role.\n\n"
        f"CANDIDATE PHRASES (raw, noisy — extracted by a keyword algorithm):\n"
        f"{candidates_block}\n\n"
        f"THEMES (raw representative sentences from clustering):\n{themes_block}\n\n"
        f"Tasks:\n"
        f"1. From the candidate phrases, keep ONLY genuine skills, technologies, and "
        f"responsibilities relevant to the role. Drop company names, city/location "
        f"names, legal/EEO/application boilerplate, and generic filler. Return up to "
        f"{context['top_phrases']} phrases, most useful first.\n"
        f"2. For each theme, write a concise skill label of 3-7 words capturing the "
        f"underlying responsibility or skill area — not the raw sentence.\n\n"
        f"Respond with ONLY a JSON object of the form: "
        f'{{"phrases": ["phrase", ...], '
        f'"themes": [{{"id": <int>, "label": "<short label>"}}, ...]}}'
    )

    try:
        client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=os.environ["OPENROUTER_API_KEY"],
        )
        resp = client.chat.completions.create(
            model=model,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        return {
            "phrases": [str(p) for p in data.get("phrases", []) if str(p).strip()],
            "labels": {int(t["id"]): str(t["label"]) for t in data.get("themes", [])},
        }
    except Exception as exc:  # noqa: BLE001 — never let the LLM break the pipeline
        print(f"LLM review failed ({type(exc).__name__}: {exc}); "
              "using algorithmic output.", file=sys.stderr)
        return None


def write_report(
    path: Path,
    run_dir: Path,
    coverage_rows: list[dict],
    top_theme_rows: list[dict],
    jd_sentences: list[str],
    resume_sentences: list[str],
    cfg_analyze: dict,
    jobs: list[dict],
    n_jd_total: int,
    phrases: list[str],
    llm_note: str,
) -> None:
    top_jobs = cfg_analyze["report_top_n_jobs"]

    lines: list[str] = ["# Resume Gap Report", ""]

    # §1 Best-fit jobs
    lines += ["## 1. Best-fit jobs", ""]
    lines += ["| Job | Company | Location | Covered | Mean sim | Link |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in coverage_rows[:top_jobs]:
        lines.append(
            f"| {row['job_title']} | {row['company']} | {row['location']} | "
            f"{row['pct_covered_at_threshold']:.0%} | {row['mean_similarity']:.2f} | "
            f"[link]({row['job_url']}) |"
        )
    lines.append("")

    # §2 Highest-leverage themes
    lines += ["## 2. Highest-leverage themes you don't cover", ""]
    for row in top_theme_rows:
        members = row.get("_members", [])
        example = ""
        for m in members:
            if jd_sentences[m] != row["representative"]:
                example = jd_sentences[m]
                break
        heading = row.get("label") or row["representative"]
        lines += [
            f"### {heading} — {row['n_jobs']} jobs, "
            f"resume coverage {row['max_resume_similarity']:.2f}",
            "",
        ]
        if row.get("label"):
            lines.append(f"- **Representative JD line:** {row['representative']}")
        else:
            lines.append(f"- **Representative:** {row['representative']}")
        if example:
            lines.append(f"- **Example:** {example}")
        lines.append("")

    # §3 Phrases to consider adding
    lines += ["## 3. Top phrases to consider adding", ""]
    if phrases:
        lines += [f"- {p}" for p in phrases]
    else:
        lines.append("_No distinct phrases surfaced beyond what your resume already covers._")
    lines.append("")

    # §4 Run metadata
    sites = sorted({j.get("site", "") for j in jobs if j.get("site")})
    locations = sorted({j.get("search_location", "") for j in jobs if j.get("search_location")})
    new_path = run_dir / "jobs_new.jsonl"
    n_new = sum(1 for _ in new_path.open()) if new_path.exists() else 0
    lines += [
        "## 4. Run metadata",
        "",
        f"- Run: `{run_dir.name}`",
        f"- Sites: {', '.join(sites) or 'n/a'}",
        f"- Locations: {', '.join(locations) or 'n/a'}",
        f"- Jobs analyzed: {len(jobs)} (new this run: {n_new})",
        f"- JD sentences: {len(jd_sentences)} analyzed / {n_jd_total} total "
        f"({n_jd_total - len(jd_sentences)} boilerplate filtered)",
        f"- Resume sentences: {len(resume_sentences)}",
        f"- Embedding model: `{cfg_analyze['embedding_model']}`",
        f"- Coverage threshold: {cfg_analyze['coverage_threshold']}",
        f"- LLM review: {llm_note}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ------------------------------------------------------------------------ main

def main() -> None:
    parser = argparse.ArgumentParser(description="Resume gap analysis")
    parser.add_argument("--run", help="run directory (default: newest data/run_*)")
    args = parser.parse_args()

    cfg = load_config()
    analyze = cfg["analyze"]

    run_dir = find_run_dir(args.run)
    if run_dir is None or not run_dir.exists():
        print("error: no run directory found. Run the scraper first.", file=sys.stderr)
        sys.exit(1)

    jobs = read_jobs(run_dir)
    if not jobs:
        print(f"error: {run_dir / 'jobs.jsonl'} missing or empty.", file=sys.stderr)
        sys.exit(1)

    resume_text = read_resume(analyze["resume"])
    if not resume_text.strip():
        print(
            f"error: resume not found or empty at {analyze['resume']}. "
            "Place your resume markdown there.",
            file=sys.stderr,
        )
        sys.exit(1)

    resume_sentences = split_sentences(resume_text)
    jd_sentences, job_idx = build_jd_sentences(jobs)
    print(f"Loaded {len(jobs)} jobs, {len(jd_sentences)} JD sentences, "
          f"{len(resume_sentences)} resume sentences.", flush=True)

    if not jd_sentences:
        print("error: no usable JD sentences (descriptions empty?).", file=sys.stderr)
        sys.exit(1)
    if not resume_sentences:
        print("error: no usable resume sentences.", file=sys.stderr)
        sys.exit(1)

    model = load_model(analyze["embedding_model"])
    jd_emb = encode(model, jd_sentences)
    resume_emb = encode(model, resume_sentences)

    from sklearn.metrics.pairwise import cosine_similarity

    sim = cosine_similarity(jd_emb, resume_emb)

    # gaps.csv keeps every JD sentence; themes/report use the boilerplate-filtered set.
    patterns = analyze["boilerplate_patterns"]
    keep = [i for i, s in enumerate(jd_sentences) if not is_boilerplate(s, patterns)]
    jd_sentences_f = [jd_sentences[i] for i in keep]
    job_idx_f = [job_idx[i] for i in keep]
    jd_emb_f = jd_emb[keep]
    sim_f = sim[keep]
    print(f"Boilerplate filter: {len(jd_sentences)} -> {len(jd_sentences_f)} "
          f"JD sentences for theme analysis.", flush=True)

    write_gaps_csv(run_dir / "gaps.csv", jd_sentences, job_idx, jobs, resume_sentences, sim)
    coverage_rows = write_coverage_csv(
        run_dir / "coverage.csv", job_idx, jobs, sim, analyze["coverage_threshold"]
    )

    theme_rows = compute_themes(
        jd_sentences_f, job_idx_f, jobs, jd_emb_f, sim_f, analyze["kmeans_k_range"]
    )
    top_phrases = analyze["report_top_n_phrases"]
    top_theme_rows = rank_themes(theme_rows, analyze["report_top_n_themes"])

    # §3 phrase pool: sentences from the highest-leverage themes.
    leverage_members: list[int] = []
    for r in top_theme_rows:
        leverage_members += r.get("_members", [])
    leverage_text = (
        " ".join(jd_sentences_f[m] for m in leverage_members)
        or " ".join(jd_sentences_f)
    )

    # Optional LLM finishing pass — curate phrases + label themes. Falls back silently.
    review = None
    if llm_enabled(analyze):
        theme_inputs = []
        for r in top_theme_rows:
            members = r.get("_members", [])
            examples = [
                jd_sentences_f[m] for m in members[:4]
                if jd_sentences_f[m] != r["representative"]
            ][:2]
            theme_inputs.append({
                "id": r["theme_id"],
                "representative": r["representative"],
                "examples": examples,
            })
        context = {
            "n_jobs": len(jobs),
            "search_term": cfg.get("search", {}).get("term", "engineering manager"),
            "top_phrases": top_phrases,
        }
        review = llm_review(
            phrase_candidates(leverage_text), theme_inputs, context,
            analyze["llm_model"],
        )

    if review:
        phrases = review["phrases"][:top_phrases]
        for r in theme_rows:
            if r["theme_id"] in review["labels"]:
                r["label"] = review["labels"][r["theme_id"]]
        llm_note = f"applied ({analyze['llm_model']})"
        print(f"LLM review applied via {analyze['llm_model']}.", flush=True)
    else:
        section1 = " ".join(
            f"{r['job_title']} {r['company']}"
            for r in coverage_rows[:analyze["report_top_n_jobs"]]
        )
        section2 = " ".join(r["representative"] for r in top_theme_rows)
        stop_tokens = (
            _tokens(" ".join(resume_sentences)) | _tokens(section1) | _tokens(section2)
        )
        phrases = extract_phrases(leverage_text, top_phrases, stop_tokens)
        if not analyze.get("llm_review"):
            llm_note = "not applied (disabled in config)"
        elif not os.environ.get("OPENROUTER_API_KEY"):
            llm_note = "not applied (OPENROUTER_API_KEY not set)"
            print("LLM review enabled but OPENROUTER_API_KEY not set; "
                  "using algorithmic output.", flush=True)
        else:
            llm_note = "not applied (call failed — see stderr)"

    write_themes_csv(run_dir / "themes.csv", theme_rows)
    write_report(
        run_dir / "report.md", run_dir, coverage_rows, top_theme_rows,
        jd_sentences_f, resume_sentences, analyze, jobs, len(jd_sentences),
        phrases, llm_note,
    )

    print(f"Wrote gaps.csv, coverage.csv, themes.csv, report.md to {run_dir}")


if __name__ == "__main__":
    main()
