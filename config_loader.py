"""Strict config loader: config/base.yaml + a profile -> validated pydantic models.

A profile file (config/<profile>.yaml) is deep-merged on top of base.yaml.
No fallback values. A missing, extra, or wrong-typed key raises and stops.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchConfig(_Strict):
    term: str
    locations: list[str]
    sites: list[str]
    results_per_location: int
    hours_old: int


class ScrapeConfig(_Strict):
    mode: Literal["new", "all"]


class OutputConfig(_Strict):
    write_markdown: bool


class AnalyzeConfig(_Strict):
    resume: str
    embedding_model: str
    coverage_threshold: float
    kmeans_k_range: list[int]
    report_top_n_jobs: int
    report_top_n_themes: int
    report_top_n_phrases: int
    llm_review: bool
    llm_model: str
    boilerplate_patterns: list[str]


class SeniorityBucket(_Strict):
    name: str
    pattern: str


class Config(_Strict):
    search: SearchConfig
    scrape: ScrapeConfig
    output: OutputConfig
    analyze: AnalyzeConfig
    seniority_buckets: list[SeniorityBucket]


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override onto base. Dicts merge; scalars/lists replace."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_mapping(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{label} config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{label} config is empty or not a mapping: {path}")
    return raw


def load_config(config_dir: Path, profile: str) -> Config:
    """Load config/base.yaml, deep-merge config/<profile>.yaml on top, validate.

    No fallback values: the merged result must satisfy every required field.
    Raises on any problem; never falls back.
    """
    if not profile or "/" in profile or "\\" in profile or profile.startswith("."):
        raise ValueError(f"invalid profile name: {profile!r}")
    base = _read_mapping(config_dir / "base.yaml", "base")
    override = _read_mapping(config_dir / f"{profile}.yaml", f"profile '{profile}'")
    return Config.model_validate(_deep_merge(base, override))  # raises ValidationError
