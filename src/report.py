"""Render the analysis outputs: CSV files and the markdown report."""

import csv
from pathlib import Path

from pydantic import BaseModel

from config_loader import AnalyzeConfig
from models import CoverageRow, JobPosting, Theme


def write_csv(path: Path, rows: list[BaseModel], fieldnames: list[str]) -> None:
    """Write each model as a CSV row; model fields not in `fieldnames` are dropped."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())


def _best_fit_jobs_section(coverage_rows: list[CoverageRow], top_jobs: int) -> list[str]:
    """§1 — a table of the jobs the resume covers best."""
    lines = ["## 1. Best-fit jobs", "",
             "| Job | Company | Location | Covered | Mean sim | Link |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in coverage_rows[:top_jobs]:
        lines.append(
            f"| {row.job_title} | {row.company} | {row.location} | "
            f"{row.pct_covered_at_threshold:.0%} | {row.mean_similarity:.2f} | "
            f"[link]({row.job_url}) |"
        )
    return lines + [""]


def _leverage_themes_section(top_theme_rows: list[Theme],
                             jd_sentences: list[str]) -> list[str]:
    """§2 — the highest-leverage themes, each with a representative + example line."""
    lines = ["## 2. Highest-leverage themes you don't cover", ""]
    for row in top_theme_rows:
        example = next((jd_sentences[m] for m in row.members
                        if jd_sentences[m] != row.representative), "")
        heading = row.label or row.representative
        lines += [
            f"### {heading} — {row.n_jobs} jobs, "
            f"resume coverage {row.max_resume_similarity:.2f}",
            "",
        ]
        rep_label = "Representative JD line" if row.label else "Representative"
        lines.append(f"- **{rep_label}:** {row.representative}")
        if example:
            lines.append(f"- **Example:** {example}")
        lines.append("")
    return lines


def _phrases_section(phrases: list[str]) -> list[str]:
    """§3 — phrases worth adding to the resume."""
    lines = ["## 3. Top phrases to consider adding", ""]
    if phrases:
        lines += [f"- {p}" for p in phrases]
    else:
        lines.append("_No distinct phrases surfaced beyond what your resume already covers._")
    return lines + [""]


def _run_metadata_section(run_dir: Path, jobs: list[JobPosting],
                          jd_sentences: list[str], resume_sentences: list[str],
                          cfg_analyze: AnalyzeConfig, n_jd_total: int,
                          llm_note: str) -> list[str]:
    """§4 — what this run scraped and analyzed."""
    sites = sorted({j.site for j in jobs if j.site})
    locations = sorted({j.search_location for j in jobs if j.search_location})
    new_path = run_dir / "jobs_new.jsonl"
    n_new = sum(1 for _ in new_path.open()) if new_path.exists() else 0
    return [
        "## 4. Run metadata",
        "",
        f"- Run: `{run_dir.name}`",
        f"- Sites: {', '.join(sites) or 'n/a'}",
        f"- Locations: {', '.join(locations) or 'n/a'}",
        f"- Jobs analyzed: {len(jobs)} (new this run: {n_new})",
        f"- JD sentences: {len(jd_sentences)} analyzed / {n_jd_total} total "
        f"({n_jd_total - len(jd_sentences)} boilerplate filtered)",
        f"- Resume sentences: {len(resume_sentences)}",
        f"- Embedding model: `{cfg_analyze.embedding_model}`",
        f"- Coverage threshold: {cfg_analyze.coverage_threshold}",
        f"- LLM review: {llm_note}",
        "",
    ]


def write_report(
    path: Path,
    run_dir: Path,
    coverage_rows: list[CoverageRow],
    top_theme_rows: list[Theme],
    jd_sentences: list[str],
    resume_sentences: list[str],
    cfg_analyze: AnalyzeConfig,
    jobs: list[JobPosting],
    n_jd_total: int,
    phrases: list[str],
    llm_note: str,
) -> None:
    """Assemble report.md: best-fit jobs, leverage themes, phrases, run metadata."""
    lines = (
        ["# Resume Gap Report", ""]
        + _best_fit_jobs_section(coverage_rows, cfg_analyze.report_top_n_jobs)
        + _leverage_themes_section(top_theme_rows, jd_sentences)
        + _phrases_section(phrases)
        + _run_metadata_section(run_dir, jobs, jd_sentences, resume_sentences,
                                cfg_analyze, n_jd_total, llm_note)
    )
    path.write_text("\n".join(lines), encoding="utf-8")
