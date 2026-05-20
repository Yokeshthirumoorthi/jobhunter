"""Resume-vs-JD matching tables: per-sentence gaps and per-job coverage."""

from collections import defaultdict

import numpy as np

from models import CoverageRow, GapRow, JobPosting
from sentences import JdSentenceSet

GAP_FIELDS = list(GapRow.model_fields)
COVERAGE_FIELDS = list(CoverageRow.model_fields)


def gap_rows(jd: JdSentenceSet, jobs: list[JobPosting],
             resume_sentences: list[str]) -> list[GapRow]:
    """One row per JD sentence: the sentence with its closest resume match and
    similarity. Sorted weakest match first — the biggest gaps on top."""
    sim = jd.similarity
    best = sim.max(axis=1) if sim.size else np.zeros(len(jd.texts))
    best_idx = sim.argmax(axis=1) if sim.size else np.zeros(len(jd.texts), dtype=int)
    rows: list[GapRow] = []
    for i, sentence in enumerate(jd.texts):
        job = jobs[jd.job_index[i]]
        rows.append(GapRow(
            jd_sentence=sentence,
            job_title=job.title,
            company=job.company,
            location=job.search_location or job.location,
            best_resume_match=resume_sentences[best_idx[i]] if resume_sentences else "",
            similarity=round(float(best[i]), 4),
            job_url=job.job_url,
        ))
    rows.sort(key=lambda r: r.similarity)
    return rows


def coverage_rows(jd: JdSentenceSet, jobs: list[JobPosting],
                  threshold: float) -> list[CoverageRow]:
    """One row per job: how much of its JD the resume covers (mean similarity
    and the fraction of sentences above `threshold`). Sorted best-fit first."""
    sim = jd.similarity
    best = sim.max(axis=1) if sim.size else np.zeros(len(jd.job_index))
    per_job: dict[int, list[float]] = defaultdict(list)
    for i, ji in enumerate(jd.job_index):
        per_job[ji].append(float(best[i]))

    rows: list[CoverageRow] = []
    for ji, job in enumerate(jobs):
        sims = per_job.get(ji, [])
        n = len(sims)
        rows.append(CoverageRow(
            job_title=job.title,
            company=job.company,
            location=job.search_location or job.location,
            n_sentences=n,
            mean_similarity=round(sum(sims) / n, 4) if n else 0.0,
            pct_covered_at_threshold=(
                round(sum(1 for s in sims if s >= threshold) / n, 4) if n else 0.0
            ),
            job_url=job.job_url,
        ))
    rows.sort(key=lambda r: (r.pct_covered_at_threshold, r.mean_similarity),
              reverse=True)
    return rows
