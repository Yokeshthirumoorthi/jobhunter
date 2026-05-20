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
    top_jobs = cfg_analyze.report_top_n_jobs

    lines: list[str] = ["# Resume Gap Report", ""]

    # §1 Best-fit jobs
    lines += ["## 1. Best-fit jobs", ""]
    lines += ["| Job | Company | Location | Covered | Mean sim | Link |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in coverage_rows[:top_jobs]:
        lines.append(
            f"| {row.job_title} | {row.company} | {row.location} | "
            f"{row.pct_covered_at_threshold:.0%} | {row.mean_similarity:.2f} | "
            f"[link]({row.job_url}) |"
        )
    lines.append("")

    # §2 Highest-leverage themes
    lines += ["## 2. Highest-leverage themes you don't cover", ""]
    for row in top_theme_rows:
        example = ""
        for m in row.members:
            if jd_sentences[m] != row.representative:
                example = jd_sentences[m]
                break
        heading = row.label or row.representative
        lines += [
            f"### {heading} — {row.n_jobs} jobs, "
            f"resume coverage {row.max_resume_similarity:.2f}",
            "",
        ]
        if row.label:
            lines.append(f"- **Representative JD line:** {row.representative}")
        else:
            lines.append(f"- **Representative:** {row.representative}")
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
    sites = sorted({j.site for j in jobs if j.site})
    locations = sorted({j.search_location for j in jobs if j.search_location})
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
        f"- Embedding model: `{cfg_analyze.embedding_model}`",
        f"- Coverage threshold: {cfg_analyze.coverage_threshold}",
        f"- LLM review: {llm_note}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
