import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config_loader import SeniorityBucket, load_config  # noqa: E402
from scraper import bucket_seniority  # noqa: E402


def _load_buckets() -> list[SeniorityBucket]:
    candidates = [
        Path("/app/config"),
        Path(__file__).resolve().parent.parent / "config",
    ]
    for cfg_dir in candidates:
        if cfg_dir.exists():
            return load_config(cfg_dir, "ai_engineer_manager").seniority_buckets
    pytest.skip("config/ not found (mount it for `just test`)")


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
