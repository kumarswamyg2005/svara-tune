"""Test 5: one decode config, shared by baseline and fine-tuned evaluation, with a stable hash."""

from svara import decode, evaluate

# Changing decode settings must be a deliberate act: update this hash and re-run every baseline.
EXPECTED_HASH = "FILL_IN_AT_STEP_5"


def test_decode_config_is_greedy_english_no_timestamps():
    c = decode.decode_config()
    assert c["language"] == "en" and c["task"] == "transcribe"
    assert c["num_beams"] == 1 and c["do_sample"] is False
    assert c["return_timestamps"] is False
    assert c["sampling_rate"] == 16_000


def test_same_config_for_baseline_and_finetuned():
    assert evaluate.eval_settings(adapter=None) == evaluate.eval_settings(adapter="runs/x/adapter")
    assert evaluate.eval_settings(adapter=None)["decode_config"] == decode.decode_config()


def test_hash_is_stable():
    assert decode.decode_config_hash() == decode.decode_config_hash() == EXPECTED_HASH
