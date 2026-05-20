import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from models import JobPosting, Theme  # noqa: E402
from sentences import JdSentenceSet  # noqa: E402
from themes import THEME_FIELDS, choose_cluster_count, compute_themes, rank_themes  # noqa: E402


def _theme(theme_id, n_jobs, max_resume_similarity):
    return Theme(theme_id=theme_id, representative="r", n_sentences=1,
                 n_jobs=n_jobs, max_resume_similarity=max_resume_similarity)


def test_rank_themes_orders_by_leverage_and_truncates():
    themes = [
        _theme(0, n_jobs=4, max_resume_similarity=0.5),   # 4 * 0.5 = 2.0
        _theme(1, n_jobs=6, max_resume_similarity=0.1),   # 6 * 0.9 = 5.4
        _theme(2, n_jobs=2, max_resume_similarity=0.5),   # 2 * 0.5 = 1.0
    ]
    assert [t.theme_id for t in rank_themes(themes, top_n=2)] == [1, 0]


def test_choose_cluster_count_finds_two_obvious_clusters():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    cluster_a = rng.normal(0.0, 0.01, size=(15, 4)) + np.array([1.0, 0, 0, 0])
    cluster_b = rng.normal(0.0, 0.01, size=(15, 4)) + np.array([0, 1.0, 0, 0])
    embeddings = np.vstack([cluster_a, cluster_b]).astype(np.float32)
    assert choose_cluster_count(embeddings, [2, 6]) == 2


def test_compute_themes_returns_theme_models():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    jd = JdSentenceSet(
        texts=[f"sentence number {i}" for i in range(20)],
        job_index=[i % 4 for i in range(20)],
        embeddings=rng.normal(size=(20, 8)).astype(np.float32),
        similarity=rng.random((20, 3)).astype(np.float32),
    )
    jobs = [JobPosting(job_url=f"u{i}") for i in range(4)]
    themes = compute_themes(jd, jobs, [2, 5])
    assert themes and all(isinstance(t, Theme) for t in themes)
    assert set(THEME_FIELDS) <= set(Theme.model_fields)
