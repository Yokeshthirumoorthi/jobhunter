"""Resume-vs-JD matching tables: per-sentence gaps and per-job coverage."""

from collections import defaultdict

import numpy as np

from sentences import JdSentenceSet

GAP_FIELDS = ["jd_sentence", "job_title", "company", "location",
              "best_resume_match", "similarity", "job_url"]

COVERAGE_FIELDS = ["job_title", "company", "location", "n_sentences",
                   "mean_similarity", "pct_covered_at_threshold", "job_url"]


def gap_rows(jd: JdSentenceSet, jobs: list[dict],
             resume_sentences: list[str]) -> list[dict]:
    """One row per JD sentence: the sentence with its closest resume match and
    similarity. Sorted weakest match first — the biggest gaps on top."""
    sim = jd.similarity
    best = sim.max(axis=1) if sim.size else np.zeros(len(jd.texts))
    best_idx = sim.argmax(axis=1) if sim.size else np.zeros(len(jd.texts), dtype=int)
    rows = []
    for i, sentence in enumerate(jd.texts):
        job = jobs[jd.job_index[i]]
        rows.append({
            "jd_sentence": sentence,
            "job_title": job.get("title", ""),
            "company": job.get("company", ""),
            "location": job.get("search_location", job.get("location", "")),
            "best_resume_match": resume_sentences[best_idx[i]] if resume_sentences else "",
            "similarity": round(float(best[i]), 4),
            "job_url": job.get("job_url", ""),
        })
    rows.sort(key=lambda r: r["similarity"])
    return rows


def coverage_rows(jd: JdSentenceSet, jobs: list[dict],
                  threshold: float) -> list[dict]:
    """One row per job: how much of its JD the resume covers (mean similarity
    and the fraction of sentences above `threshold`). Sorted best-fit first."""
    sim = jd.similarity
    best = sim.max(axis=1) if sim.size else np.zeros(len(jd.job_index))
    per_job: dict[int, list[float]] = defaultdict(list)
    for i, ji in enumerate(jd.job_index):
        per_job[ji].append(float(best[i]))

    rows = []
    for ji, job in enumerate(jobs):
        sims = per_job.get(ji, [])
        n = len(sims)
        mean_sim = round(sum(sims) / n, 4) if n else 0.0
        pct = round(sum(1 for s in sims if s >= threshold) / n, 4) if n else 0.0
        rows.append({
            "job_title": job.get("title", ""),
            "company": job.get("company", ""),
            "location": job.get("search_location", job.get("location", "")),
            "n_sentences": n,
            "mean_similarity": mean_sim,
            "pct_covered_at_threshold": pct,
            "job_url": job.get("job_url", ""),
        })
    rows.sort(key=lambda r: (r["pct_covered_at_threshold"], r["mean_similarity"]),
              reverse=True)
    return rows
