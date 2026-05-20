import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jsonl_writer import to_json_scalar, to_record, write_jsonl  # noqa: E402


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
