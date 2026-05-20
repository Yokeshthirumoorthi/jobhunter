import csv
import sys
from pathlib import Path

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config_loader import AnalyzeConfig  # noqa: E402
from models import CoverageRow, JobPosting, Theme  # noqa: E402
from report import write_csv, write_report  # noqa: E402


class _Row(BaseModel):
    a: int
    b: str


def test_write_csv_roundtrip(tmp_path):
    path = tmp_path / "out.csv"
    write_csv(path, [_Row(a=1, b="x"), _Row(a=2, b="y")], ["a", "b"])
    with path.open() as f:
        assert list(csv.DictReader(f)) == [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}]


def _analyze_cfg() -> AnalyzeConfig:
    return AnalyzeConfig(
        resume="data/resumes/resume.md",
        embedding_model="BAAI/bge-small-en-v1.5",
        coverage_threshold=0.6,
        kmeans_k_range=[4, 10],
        report_top_n_jobs=5,
        report_top_n_themes=5,
        report_top_n_phrases=10,
        llm_review=False,
        llm_model="anthropic/claude-3.5-haiku",
        boilerplate_patterns=["sponsorship"],
    )


def test_write_report_assembles_every_section(tmp_path):
    run_dir = tmp_path / "run_x"
    run_dir.mkdir()
    coverage = [CoverageRow(job_title="Eng", company="Acme", location="US",
                            n_sentences=3, mean_similarity=0.42,
                            pct_covered_at_threshold=0.5, job_url="u")]
    themes = [Theme(theme_id=0, representative="own the roadmap", n_sentences=2,
                    n_jobs=4, max_resume_similarity=0.3, members=[0, 1])]
    report = run_dir / "report.md"
    write_report(report, run_dir, coverage, themes,
                 ["own the roadmap", "ship the thing"], ["resume line"],
                 _analyze_cfg(), [JobPosting(site="linkedin")], 5,
                 ["data pipelines"], "not applied (disabled in config)")
    text = report.read_text()
    assert "# Resume Gap Report" in text
    assert "## 1. Best-fit jobs" in text
    assert "## 2. Highest-leverage themes" in text
    assert "## 3. Top phrases" in text
    assert "## 4. Run metadata" in text
