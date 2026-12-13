"""Test 9: evaluate.py end to end on CPU, whisper-tiny, 5 synthetic clips (macOS `say`)."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from svara.decode import decode_config_hash

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests/fixtures/smoke/manifest.jsonl"


@pytest.mark.slow
def test_evaluate_end_to_end_on_cpu(tmp_path):
    start = time.time()
    cmd = [
        sys.executable,
        str(ROOT / "scripts/evaluate.py"),
        "--model",
        "openai/whisper-tiny",
        "--split",
        "shopping_mini",
        "--manifest",
        str(MANIFEST),
        "--device",
        "cpu",
        "--out",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True, timeout=120)
    assert time.time() - start < 120
    run = tmp_path / "shopping_mini__openai-whisper-tiny"
    r = json.loads((run / "results.json").read_text())
    preds = [json.loads(x) for x in (run / "predictions.jsonl").read_text().splitlines()]
    assert len(preds) == r["n_utterances"] == 5
    assert r["decode_config_hash"] == decode_config_hash()
    assert 0 <= r["wer"] < 0.6, r["wer"]  # clean synthetic speech: tiny should mostly get it
    assert r["wer_ci95"][0] <= r["wer"] <= r["wer_ci95"][1]
    for key in ("model_id", "provenance", "decode_config", "n_speakers"):
        assert key in r
