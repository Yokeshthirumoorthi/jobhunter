import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from models import JobPosting  # noqa: E402
from sentences import (  # noqa: E402
    JdSentenceSet,
    build_jd_sentences,
    is_boilerplate,
    split_sentences,
)


def test_is_boilerplate_matches_a_pattern():
    assert is_boilerplate("We are an equal-opportunity employer",
                          [r"equal[\s-]opportunity"])


def test_is_boilerplate_keeps_a_clean_sentence():
    assert not is_boilerplate("Build and scale distributed backend services",
                              ["sponsorship"])


def test_is_boilerplate_drops_a_dangling_fragment():
    # a sentence ending on a function word is a sentence-split artifact
    assert is_boilerplate("We are looking for a", [])


def test_without_boilerplate_filters_every_aligned_array():
    jd = JdSentenceSet(
        texts=["own the platform roadmap", "visa sponsorship is unavailable"],
        job_index=[0, 1],
        embeddings=np.array([[1.0, 2.0], [3.0, 4.0]]),
        similarity=np.array([[0.5], [0.9]]),
    )
    kept = jd.without_boilerplate(["sponsorship"])
    assert kept.texts == ["own the platform roadmap"]
    assert kept.job_index == [0]
    assert kept.embeddings.tolist() == [[1.0, 2.0]]
    assert kept.similarity.tolist() == [[0.5]]


def test_split_sentences_strips_bullets_and_keeps_long_lines():
    pytest.importorskip("nltk")
    resume = "- Led a platform team of twelve engineers.\n- Shipped it."
    sentences = split_sentences(resume)
    assert "Led a platform team of twelve engineers." in sentences
    assert all(len(s.split()) >= 4 for s in sentences)  # "Shipped it." dropped (too short)


def test_build_jd_sentences_tracks_the_source_job():
    pytest.importorskip("nltk")
    jobs = [JobPosting(description="Own the roadmap for our growing data platform."),
            JobPosting(description="")]
    jd_texts, jd_job_index = build_jd_sentences(jobs)
    assert len(jd_texts) == len(jd_job_index)
    assert jd_texts and all(idx == 0 for idx in jd_job_index)
