import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from phrases import extract_phrases, tokens  # noqa: E402


def test_tokens_lowercases_and_splits_on_non_alphanumerics():
    assert tokens("Kubernetes, Go-lang & CI/CD!") == {"kubernetes", "go", "lang", "ci", "cd"}


def test_extract_phrases_returns_multiword_phrases_within_limit():
    pytest.importorskip("yake")
    text = (
        "We need strong experience building distributed data pipelines and "
        "scalable machine learning platforms for production workloads. "
        "Distributed data pipelines and machine learning platforms are core."
    )
    phrases = extract_phrases(text, top_n=3, stop_tokens=set())
    assert len(phrases) <= 3
    assert all(len(p.split()) >= 2 for p in phrases)
