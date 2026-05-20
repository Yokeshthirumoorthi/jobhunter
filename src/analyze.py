"""Resume gap analysis — pipeline orchestrator.

Reads a scrape run's jobs.jsonl + the user's resume, embeds every sentence,
and writes gaps.csv / coverage.csv / themes.csv / report.md into the run dir.

The pipeline stages live in their own modules: sentences, embeddings, coverage,
themes, phrases, llm_review, report. `main()` below wires them together.
"""

import argparse
import os
import sys
from pathlib import Path

from config_loader import load_config
from coverage import COVERAGE_FIELDS, GAP_FIELDS, coverage_rows, gap_rows
from embeddings import encode, load_model, similarity_matrix
from jsonl_io import read_jsonl
from llm_review import llm_enabled, llm_review
from phrases import extract_phrases, phrase_candidates, tokens
from report import write_csv, write_report
from sentences import JdSentenceSet, build_jd_sentences, split_sentences
from themes import THEME_FIELDS, compute_themes, rank_themes

CONFIG_DIR = Path("/app/config")
DATA_DIR = Path("/app/data")
APP_ROOT = Path("/app")


# ----------------------------------------------------------------------- input

def find_run_dir(arg_run: str | None) -> Path | None:
    """The run directory to analyze: --run if given, else the newest data/run_*."""
    if arg_run:
        p = Path(arg_run)
        return p if p.is_absolute() else (DATA_DIR / p)
    runs = sorted(DATA_DIR.glob("run_*"))
    return runs[-1] if runs else None


def read_resume(resume_cfg: str) -> str:
    """Read the resume markdown; empty string when the file is missing."""
    p = Path(resume_cfg)
    if not p.is_absolute():
        p = APP_ROOT / p
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")


# ------------------------------------------------------------- phrase selection

def select_phrases_and_labels(jd_relevant, top_themes, coverage, resume_sentences,
                              jobs, cfg):
    """Curate the report's phrase list and theme labels: the LLM finishing pass
    when it is enabled and reachable, otherwise the algorithmic fallback.

    Returns (phrases, {theme_id: label}, llm_note)."""
    analyze = cfg.analyze
    top_phrases = analyze.report_top_n_phrases

    # §3 phrase pool: the sentences of the highest-leverage themes.
    leverage_members: list[int] = []
    for theme in top_themes:
        leverage_members += theme.get("_members", [])
    leverage_text = (
        " ".join(jd_relevant.texts[m] for m in leverage_members)
        or " ".join(jd_relevant.texts)
    )

    review = None
    if llm_enabled(analyze):
        theme_inputs = []
        for theme in top_themes:
            members = theme.get("_members", [])
            examples = [
                jd_relevant.texts[m] for m in members[:4]
                if jd_relevant.texts[m] != theme["representative"]
            ][:2]
            theme_inputs.append({
                "id": theme["theme_id"],
                "representative": theme["representative"],
                "examples": examples,
            })
        context = {
            "n_jobs": len(jobs),
            "search_term": cfg.search.term,
            "top_phrases": top_phrases,
        }
        review = llm_review(phrase_candidates(leverage_text), theme_inputs,
                            context, analyze.llm_model)

    if review:
        print(f"LLM review applied via {analyze.llm_model}.", flush=True)
        return (review["phrases"][:top_phrases], review["labels"],
                f"applied ({analyze.llm_model})")

    # Algorithmic fallback — drop tokens already covered by the resume/report.
    section1 = " ".join(
        f"{r['job_title']} {r['company']}"
        for r in coverage[:analyze.report_top_n_jobs]
    )
    section2 = " ".join(r["representative"] for r in top_themes)
    stop_tokens = (
        tokens(" ".join(resume_sentences)) | tokens(section1) | tokens(section2)
    )
    phrases = extract_phrases(leverage_text, top_phrases, stop_tokens)
    if not analyze.llm_review:
        llm_note = "not applied (disabled in config)"
    elif not os.environ.get("OPENROUTER_API_KEY"):
        llm_note = "not applied (OPENROUTER_API_KEY not set)"
        print("LLM review enabled but OPENROUTER_API_KEY not set; "
              "using algorithmic output.", flush=True)
    else:
        llm_note = "not applied (call failed — see stderr)"
    return phrases, {}, llm_note


# ------------------------------------------------------------------------ main

def main() -> None:
    parser = argparse.ArgumentParser(description="Resume gap analysis")
    parser.add_argument("--run", help="run directory (default: newest data/run_*)")
    parser.add_argument("--profile", required=True,
                        help="config profile name (config/<profile>.yaml)")
    args = parser.parse_args()

    try:
        cfg = load_config(CONFIG_DIR, args.profile)
    except Exception as e:  # FileNotFoundError | ValueError | ValidationError
        print(f"config error: {e}", file=sys.stderr)
        sys.exit(1)
    analyze = cfg.analyze

    run_dir = find_run_dir(args.run)
    if run_dir is None or not run_dir.exists():
        print("error: no run directory found. Run the scraper first.", file=sys.stderr)
        sys.exit(1)

    jobs = read_jsonl(run_dir / "jobs.jsonl")
    if not jobs:
        print(f"error: {run_dir / 'jobs.jsonl'} missing or empty.", file=sys.stderr)
        sys.exit(1)

    resume_text = read_resume(analyze.resume)
    if not resume_text.strip():
        print(
            f"error: resume not found or empty at {analyze.resume}. "
            "Place your resume markdown there.",
            file=sys.stderr,
        )
        sys.exit(1)

    resume_sentences = split_sentences(resume_text)
    jd_texts, jd_job_index = build_jd_sentences(jobs)
    print(f"Loaded {len(jobs)} jobs, {len(jd_texts)} JD sentences, "
          f"{len(resume_sentences)} resume sentences.", flush=True)
    if not jd_texts:
        print("error: no usable JD sentences (descriptions empty?).", file=sys.stderr)
        sys.exit(1)
    if not resume_sentences:
        print("error: no usable resume sentences.", file=sys.stderr)
        sys.exit(1)

    # Embed every sentence; score each JD sentence against every resume sentence.
    model = load_model(analyze.embedding_model)
    jd_emb = encode(model, jd_texts)
    jd = JdSentenceSet(jd_texts, jd_job_index, jd_emb,
                       similarity_matrix(jd_emb, encode(model, resume_sentences)))

    # gaps.csv + coverage.csv score every JD sentence.
    write_csv(run_dir / "gaps.csv", gap_rows(jd, jobs, resume_sentences), GAP_FIELDS)
    coverage = coverage_rows(jd, jobs, analyze.coverage_threshold)
    write_csv(run_dir / "coverage.csv", coverage, COVERAGE_FIELDS)

    # themes/report ignore EEO/legal/benefits boilerplate.
    jd_relevant = jd.without_boilerplate(analyze.boilerplate_patterns)
    print(f"Boilerplate filter: {len(jd.texts)} -> {len(jd_relevant.texts)} "
          f"JD sentences for theme analysis.", flush=True)
    themes = compute_themes(jd_relevant, jobs, analyze.kmeans_k_range)
    top_themes = rank_themes(themes, analyze.report_top_n_themes)

    phrases, theme_labels, llm_note = select_phrases_and_labels(
        jd_relevant, top_themes, coverage, resume_sentences, jobs, cfg)
    for theme in themes:
        if theme["theme_id"] in theme_labels:
            theme["label"] = theme_labels[theme["theme_id"]]

    write_csv(run_dir / "themes.csv",
              [{k: t.get(k, "") for k in THEME_FIELDS} for t in themes],
              THEME_FIELDS)
    write_report(run_dir / "report.md", run_dir, coverage, top_themes,
                 jd_relevant.texts, resume_sentences, analyze, jobs,
                 len(jd.texts), phrases, llm_note)

    print(f"Wrote gaps.csv, coverage.csv, themes.csv, report.md to {run_dir}")


if __name__ == "__main__":
    main()
