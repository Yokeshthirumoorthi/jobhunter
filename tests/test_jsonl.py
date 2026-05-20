import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jsonl_io import (  # noqa: E402
    read_jsonl,
    seen_job_urls,
    to_json_scalar,
    to_record,
    write_jsonl,
)


def test_to_json_scalar_passes_through_scalars():
    assert to_json_scalar("hello") == "hello"
    assert to_json_scalar(42) == 42
    assert to_json_scalar(3.5) == 3.5
    assert to_json_scalar(True) is True


def test_to_json_scalar_missing_becomes_none():
    assert to_json_scalar(None) is None
    assert to_json_scalar(float("nan")) is None
    assert to_json_scalar(pd.NaT) is None


def test_to_json_scalar_timestamp_isoformat():
    ts = pd.Timestamp("2026-05-19T12:00:00Z")
    assert to_json_scalar(ts) == ts.isoformat()
    dt = datetime(2026, 5, 19, tzinfo=timezone.utc)
    assert to_json_scalar(dt) == dt.isoformat()


def test_to_json_scalar_other_becomes_str():
    assert to_json_scalar(["a", "b"]) == "['a', 'b']"


def test_to_record_converts_every_column():
    row = pd.Series({"title": "Eng Mgr", "min_amount": float("nan"), "is_remote": True})
    assert to_record(row) == {"title": "Eng Mgr", "min_amount": None, "is_remote": True}


def test_write_jsonl_roundtrip(tmp_path):
    df = pd.DataFrame([
        {"job_url": "u1", "title": "A", "min_amount": 100.0},
        {"job_url": "u2", "title": "B", "min_amount": float("nan")},
    ])
    path = tmp_path / "jobs.jsonl"
    write_jsonl(df, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == {"job_url": "u1", "title": "A", "min_amount": 100.0}
    assert json.loads(lines[1])["min_amount"] is None


def test_write_jsonl_empty_df(tmp_path):
    path = tmp_path / "empty.jsonl"
    write_jsonl(pd.DataFrame(), path)
    assert path.read_text() == ""


def test_write_jsonl_preserves_unicode(tmp_path):
    path = tmp_path / "u.jsonl"
    write_jsonl(pd.DataFrame([{"company": "Naïve Café"}]), path)
    assert json.loads(path.read_text(encoding="utf-8"))["company"] == "Naïve Café"


def test_read_jsonl_roundtrip(tmp_path):
    df = pd.DataFrame([{"job_url": "u1", "title": "A"},
                       {"job_url": "u2", "title": "B"}])
    path = tmp_path / "jobs.jsonl"
    write_jsonl(df, path)
    assert read_jsonl(path) == [
        {"job_url": "u1", "title": "A"},
        {"job_url": "u2", "title": "B"},
    ]


def test_read_jsonl_missing_file_is_empty(tmp_path):
    assert read_jsonl(tmp_path / "nope.jsonl") == []


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text('{"job_url": "u1"}\n\n  \n{"job_url": "u2"}\n')
    assert read_jsonl(path) == [{"job_url": "u1"}, {"job_url": "u2"}]


def _make_run(data_dir, name, urls):
    run = data_dir / name
    run.mkdir(parents=True)
    write_jsonl(pd.DataFrame([{"job_url": u, "title": u} for u in urls]),
                run / "jobs.jsonl")
    return run


def test_seen_job_urls_unions_prior_runs(tmp_path):
    _make_run(tmp_path, "run_1", ["a", "b"])
    _make_run(tmp_path, "run_2", ["b", "c"])
    assert seen_job_urls(tmp_path) == {"a", "b", "c"}


def test_seen_job_urls_empty_when_no_runs(tmp_path):
    assert seen_job_urls(tmp_path) == set()


def test_seen_job_urls_ignores_non_jobs_files(tmp_path):
    run = _make_run(tmp_path, "run_1", ["a"])
    write_jsonl(pd.DataFrame([{"job_url": "x"}]), run / "jobs_new.jsonl")
    assert seen_job_urls(tmp_path) == {"a"}   # jobs_new.jsonl is not counted
