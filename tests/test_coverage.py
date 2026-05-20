import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from coverage import COVERAGE_FIELDS, GAP_FIELDS, coverage_rows, gap_rows  # noqa: E402
from models import CoverageRow, GapRow, JobPosting  # noqa: E402
from sentences import JdSentenceSet  # noqa: E402


def _jd(texts, job_index, similarity):
    return JdSentenceSet(texts, job_index, np.zeros((len(texts), 1)),
                         np.array(similarity, dtype=float))


def test_gap_rows_picks_best_match_and_sorts_weakest_first():
    jd = _jd(["jd one", "jd two"], [0, 0], [[0.2, 0.9], [0.5, 0.1]])
    jobs = [JobPosting(title="Eng", company="Acme", search_location="US", job_url="u")]
    rows = gap_rows(jd, jobs, ["resume a", "resume b"])
    assert all(isinstance(r, GapRow) for r in rows)
    assert [r.jd_sentence for r in rows] == ["jd two", "jd one"]   # weakest first
    assert rows[0].similarity == 0.5 and rows[0].best_resume_match == "resume a"
    assert rows[1].similarity == 0.9 and rows[1].best_resume_match == "resume b"
    assert rows[0].job_title == "Eng" and rows[0].location == "US"
    assert set(GAP_FIELDS) == set(GapRow.model_fields)


def test_coverage_rows_aggregates_per_job_and_sorts_best_first():
    jd = _jd(["a", "b", "c"], [0, 0, 1], [[0.8], [0.4], [0.9]])
    jobs = [JobPosting(title="J0", company="C0", search_location="US", job_url="u0"),
            JobPosting(title="J1", company="C1", search_location="CA", job_url="u1")]
    rows = coverage_rows(jd, jobs, threshold=0.6)
    assert all(isinstance(r, CoverageRow) for r in rows)
    assert [r.job_title for r in rows] == ["J1", "J0"]            # best-fit first
    assert rows[0].pct_covered_at_threshold == 1.0 and rows[0].mean_similarity == 0.9
    assert rows[1].n_sentences == 2
    assert rows[1].mean_similarity == 0.6 and rows[1].pct_covered_at_threshold == 0.5
    assert set(COVERAGE_FIELDS) == set(CoverageRow.model_fields)
