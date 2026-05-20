import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scraper import bucket_seniority  # noqa: E402


def _load_buckets() -> list[dict]:
    candidates = [
        Path("/app/config.yaml"),
        Path(__file__).resolve().parent.parent / "config.yaml",
    ]
    for path in candidates:
        if path.exists():
            return yaml.safe_load(path.read_text())["seniority_buckets"]
    pytest.skip("config.yaml not found (mount it for `just test`)")


BUCKETS = _load_buckets()


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Engineering Manager", "manager"),
        ("Senior Engineering Manager", "senior-manager"),  # first-match-wins on 'senior'
        ("Director of Engineering", "director"),
        ("VP Engineering", "vp"),
        ("Head of Platform", "head"),
        ("Lead Engineer", "manager"),  # matches 'lead' in the manager bucket
        ("Software Engineer", "other"),  # no bucket matches
    ],
)
def test_seniority_bucket(title: str, expected: str) -> None:
    assert bucket_seniority(title, BUCKETS) == expected
