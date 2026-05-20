import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jsonl_io import write_jsonl  # noqa: E402
from scraper import create_run_directory, select_unseen_jobs  # noqa: E402


def test_create_run_directory_makes_timestamped_dir(tmp_path):
    run_dir = create_run_directory(tmp_path)
    assert run_dir.is_dir()
    assert run_dir.parent == tmp_path
    assert run_dir.name.startswith("run_")


def test_select_unseen_jobs_excludes_urls_from_prior_runs(tmp_path):
    prior = tmp_path / "run_1"
    prior.mkdir()
    write_jsonl(pd.DataFrame([{"job_url": "seen-1"}, {"job_url": "seen-2"}]),
                prior / "jobs.jsonl")
    jobs = pd.DataFrame([{"job_url": "seen-1", "title": "old"},
                         {"job_url": "fresh-1", "title": "new"}])
    assert list(select_unseen_jobs(jobs, tmp_path)["job_url"]) == ["fresh-1"]


def test_select_unseen_jobs_all_new_when_no_prior_runs(tmp_path):
    jobs = pd.DataFrame([{"job_url": "a"}, {"job_url": "b"}])
    assert list(select_unseen_jobs(jobs, tmp_path)["job_url"]) == ["a", "b"]
