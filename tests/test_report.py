"""Test 10: report.py refuses to combine results with different decode-config hashes."""

import pytest
from svara.report import check_compatible

from svara.policy import PolicyViolation


def _result(run_id, decode_hash):
    return {
        "run_id": run_id,
        "decode_config_hash": decode_hash,
        "provenance": {"split_sha256": "abc"},
    }


def test_same_hash_is_accepted():
    check_compatible([_result("base", "h1"), _result("ours", "h1")])


def test_different_hash_is_refused():
    with pytest.raises(PolicyViolation, match="decode"):
        check_compatible([_result("base", "h1"), _result("ours", "h2")])
