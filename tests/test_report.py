"""Test 10: report.py refuses to combine results with different decode-config hashes."""

import pytest

from svara.policy import PolicyViolation
from svara.report import check_compatible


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


def test_two_results_for_the_same_slot_are_refused(tmp_path):
    import json

    from svara.report import load_runs

    for name, adapter in [("a", "runs/x/adapter"), ("b", "user/hub-adapter")]:
        d = tmp_path / name
        d.mkdir()
        r = {
            "run_id": name,
            "eval_set": "test",
            "model_id": "openai/whisper-small",
            "adapter": adapter,
            "wer": 0.1,
            "wer_ci95": [0.05, 0.15],
            "decode_config_hash": "h",
            "provenance": {
                "seed": 42,
                "git_commit": "c",
                "versions": {},
                "device": "cpu",
                "dataset_revision": "r",
                "limit": None,
            },
        }
        (d / "results.json").write_text(json.dumps(r))
        (d / "predictions.jsonl").write_text("")
    with pytest.raises(PolicyViolation, match="two results"):
        load_runs(tmp_path)
