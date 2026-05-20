"""Resume gap analysis.

Reads a scrape run's jobs.jsonl + the user's resume, embeds every sentence with
a local sentence-transformer, and writes gaps.csv / coverage.csv / themes.csv /
report.md into the run directory.
"""

import argparse
import csv
import json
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
    },
}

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


def write_themes_csv(
    path: Path,
    jd_sentences: list[str],
    job_idx: list[int],
    jobs: list[dict],
    jd_emb: np.ndarray,
    sim: np.ndarray,
    k_range: list[int],
) -> list[dict]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(jd_sentences)
    if n < 2:
        _write_csv(path, [], ["theme_id", "representative", "n_sentences",
                              "n_jobs", "max_resume_similarity"])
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
                "representative": jd_sentences[rep_local],
                "n_sentences": len(members),
                "n_jobs": n_jobs,
                "max_resume_similarity": round(float(best_resume[members].max()), 4),
                "_members": members.tolist(),
            }
        )
    rows.sort(key=lambda r: r["n_jobs"], reverse=True)
    _write_csv(path, [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
               ["theme_id", "representative", "n_sentences", "n_jobs", "max_resume_similarity"])
    return rows


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


_GENERIC_TOKENS = {
    "experience", "role", "team", "teams", "work", "year", "years", "skill",
    "skills", "ability", "strong", "related", "duties", "project", "projects",
    "knowledge", "good", "excellent", "required", "preferred", "plus",
}


def extract_phrases(text: str, top_n: int, stop_tokens: set[str]) -> list[str]:
    """Multi-word domain phrases only; single words and all-generic phrases dropped."""
    import yake

    extractor = yake.KeywordExtractor(n=3, top=max(top_n * 8, 40))
    candidates = sorted(extractor.extract_keywords(text), key=lambda x: x[1])
    out: list[str] = []
    seen: set[str] = set()
    for phrase, _score in candidates:
        toks = _tokens(phrase)
        if len(phrase.split()) < 2 or not toks or phrase.lower() in seen:
            continue
        if toks <= stop_tokens or toks <= _GENERIC_TOKENS:
            continue
        out.append(phrase)
        seen.add(phrase.lower())
        if len(out) >= top_n:
            break
    return out


def write_report(
    path: Path,
    run_dir: Path,
    coverage_rows: list[dict],
    theme_rows: list[dict],
    jd_sentences: list[str],
    resume_sentences: list[str],
    cfg_analyze: dict,
    jobs: list[dict],
    n_jd_total: int,
) -> None:
    top_jobs = cfg_analyze["report_top_n_jobs"]
    top_themes = cfg_analyze["report_top_n_themes"]
    top_phrases = cfg_analyze["report_top_n_phrases"]

    lines: list[str] = ["# Resume Gap Report", ""]

    # §1 Best-fit jobs
    lines += ["## 1. Best-fit jobs", ""]
    lines += ["| Job | Company | Location | Covered | Mean sim | Link |",
              "| --- | --- | --- | --- | --- | --- |"]
    section1_text = []
    for row in coverage_rows[:top_jobs]:
        lines.append(
            f"| {row['job_title']} | {row['company']} | {row['location']} | "
            f"{row['pct_covered_at_threshold']:.0%} | {row['mean_similarity']:.2f} | "
            f"[link]({row['job_url']}) |"
        )
        section1_text.append(f"{row['job_title']} {row['company']}")
    lines.append("")

    # §2 Highest-leverage themes
    lines += ["## 2. Highest-leverage themes you don't cover", ""]
    ranked = sorted(
        theme_rows,
        key=lambda r: r["n_jobs"] * (1.0 - r["max_resume_similarity"]),
        reverse=True,
    )
    section2_text = []
    leverage_members: list[int] = []
    for row in ranked[:top_themes]:
        members = row.get("_members", [])
        example = ""
        for m in members:
            if jd_sentences[m] != row["representative"]:
                example = jd_sentences[m]
                break
        lines += [
            f"### Theme {row['theme_id']} — {row['n_jobs']} jobs, "
            f"resume coverage {row['max_resume_similarity']:.2f}",
            "",
            f"- **Representative:** {row['representative']}",
        ]
        if example:
            lines.append(f"- **Example:** {example}")
        lines.append("")
        section2_text.append(row["representative"] + " " + example)
        leverage_members += members

    # §3 Phrases to consider adding
    lines += ["## 3. Top phrases to consider adding", ""]
    leverage_text = " ".join(jd_sentences[m] for m in leverage_members) or " ".join(jd_sentences)
    stop_tokens = _tokens(" ".join(resume_sentences))
    stop_tokens |= _tokens(" ".join(section1_text))
    stop_tokens |= _tokens(" ".join(section2_text))
    phrases = extract_phrases(leverage_text, top_phrases, stop_tokens)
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
    theme_rows = write_themes_csv(
        run_dir / "themes.csv", jd_sentences_f, job_idx_f, jobs, jd_emb_f, sim_f,
        analyze["kmeans_k_range"],
    )
    write_report(
        run_dir / "report.md", run_dir, coverage_rows, theme_rows,
        jd_sentences_f, resume_sentences, analyze, jobs, len(jd_sentences),
    )

    print(f"Wrote gaps.csv, coverage.csv, themes.csv, report.md to {run_dir}")


if __name__ == "__main__":
    main()
