"""Pydantic data models for the analysis pipeline.

The fixed-schema records that flow between the stage modules — job postings,
CSV rows, theme clusters, and the LLM review payloads.
"""

from pydantic import BaseModel

from jsonl_io import JobRecord


class JobPosting(BaseModel):
    """One scraped job posting — the fields the analysis reads."""

    title: str = ""
    company: str = ""
    location: str = ""
    search_location: str = ""
    job_url: str = ""
    description: str = ""
    site: str = ""

    @classmethod
    def from_record(cls, record: JobRecord) -> "JobPosting":
        """Build from a raw jobs.jsonl record; missing/None values become ""."""
        return cls(**{name: str(record.get(name) or "") for name in cls.model_fields})


class GapRow(BaseModel):
    """A gaps.csv row: one JD sentence and its closest resume match."""

    jd_sentence: str
    job_title: str
    company: str
    location: str
    best_resume_match: str
    similarity: float
    job_url: str


class CoverageRow(BaseModel):
    """A coverage.csv row: how much of one job's JD the resume covers."""

    job_title: str
    company: str
    location: str
    n_sentences: int
    mean_similarity: float
    pct_covered_at_threshold: float
    job_url: str


class Theme(BaseModel):
    """A JD-sentence cluster. `members` indexes into the theme-analysis texts."""

    theme_id: int
    label: str = ""
    representative: str
    n_sentences: int
    n_jobs: int
    max_resume_similarity: float
    members: list[int] = []


class ThemeInput(BaseModel):
    """A theme handed to the LLM reviewer."""

    id: int
    representative: str
    examples: list[str] = []


class LlmContext(BaseModel):
    """Context values for the LLM review prompt."""

    n_jobs: int
    search_term: str
    top_phrases: int


class LlmReview(BaseModel):
    """The LLM reviewer's output: curated phrases and theme labels."""

    phrases: list[str]
    labels: dict[int, str]
