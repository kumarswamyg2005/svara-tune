"""Test 6: clips > 30 s and empty transcripts are dropped, and counts are logged."""

import logging

from svara.data import filter_clips


def test_filter_drops_long_and_empty_and_logs(caplog):
    rows = [
        {"id": "ok", "duration": 5.0, "text": "hello"},
        {"id": "edge", "duration": 30.0, "text": "exactly thirty seconds is kept"},
        {"id": "long", "duration": 30.01, "text": "too long"},
        {"id": "empty", "duration": 3.0, "text": "   "},
        {"id": "none", "duration": 3.0, "text": None},
    ]
    with caplog.at_level(logging.INFO):
        kept, counts = filter_clips(rows)
    assert [r["id"] for r in kept] == ["ok", "edge"]
    assert counts == {"input": 5, "too_long": 1, "empty_text": 2, "kept": 2}
    assert "too_long=1" in caplog.text and "empty_text=2" in caplog.text
