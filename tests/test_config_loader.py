import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError  # noqa: E402

from config_loader import Config, SeniorityBucket, load_config  # noqa: E402

# base.yaml — everything except search.term (a profile must supply it).
BASE = {
    "search": {
        "locations": ["United States", "Canada"],
        "sites": ["linkedin", "indeed"],
        "results_per_location": 10,
        "hours_old": 72,
    },
    "scrape": {"mode": "new"},
    "output": {"write_markdown": True},
    "analyze": {
        "resume": "data/resumes/resume.md",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "coverage_threshold": 0.6,
        "kmeans_k_range": [4, 10],
        "report_top_n_jobs": 5,
        "report_top_n_themes": 5,
        "report_top_n_phrases": 10,
        "llm_review": True,
        "llm_model": "anthropic/claude-3.5-haiku",
        "boilerplate_patterns": ["sponsorship", "background check"],
    },
    "seniority_buckets": [
        {"name": "vp", "pattern": r"\bvp\b"},
        {"name": "manager", "pattern": "manager|lead"},
    ],
}
PROFILE = {"search": {"term": "ai engineering manager"}}


def make_dir(tmp_path: Path, base=BASE, profiles=None) -> Path:
    d = tmp_path / "config"
    d.mkdir()
    (d / "base.yaml").write_text(yaml.safe_dump(base))
    for name, data in (profiles or {"manager": PROFILE}).items():
        (d / f"{name}.yaml").write_text(yaml.safe_dump(data))
    return d


def test_base_plus_profile_merges(tmp_path):
    cfg = load_config(make_dir(tmp_path), "manager")
    assert isinstance(cfg, Config)
    assert cfg.search.term == "ai engineering manager"   # from profile
    assert cfg.search.sites == ["linkedin", "indeed"]    # from base
    assert cfg.scrape.mode == "new"


def test_profile_overrides_base_scalar(tmp_path):
    d = make_dir(tmp_path, profiles={"p": {"search": {
        "term": "applied ai engineer", "results_per_location": 25}}})
    cfg = load_config(d, "p")
    assert cfg.search.term == "applied ai engineer"
    assert cfg.search.results_per_location == 25         # overrode base's 10


def test_profile_replaces_list(tmp_path):
    d = make_dir(tmp_path, profiles={"p": {"search": {
        "term": "x", "locations": ["Remote"]}}})
    assert load_config(d, "p").search.locations == ["Remote"]  # replaced, not merged


def test_missing_base_raises(tmp_path):
    d = tmp_path / "config"
    d.mkdir()
    (d / "manager.yaml").write_text(yaml.safe_dump(PROFILE))
    with pytest.raises(FileNotFoundError):
        load_config(d, "manager")


def test_missing_profile_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(make_dir(tmp_path), "no_such_profile")


def test_incomplete_merge_raises(tmp_path):
    # profile never supplies search.term -> merged config still missing it
    d = make_dir(tmp_path, profiles={"p": {"scrape": {"mode": "all"}}})
    with pytest.raises(ValidationError):
        load_config(d, "p")


def test_unknown_key_rejected(tmp_path):
    d = make_dir(tmp_path, profiles={"p": {"search": {"term": "x", "typo": 1}}})
    with pytest.raises(ValidationError):
        load_config(d, "p")


def test_unsafe_profile_name_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_config(make_dir(tmp_path), "../base")


def test_seniority_buckets_typed(tmp_path):
    cfg = load_config(make_dir(tmp_path), "manager")
    assert all(isinstance(b, SeniorityBucket) for b in cfg.seniority_buckets)
