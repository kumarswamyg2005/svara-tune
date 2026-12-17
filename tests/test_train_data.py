"""Training-data plumbing: label prefix/masking in the collator, corrupt-audio handling."""

import io

import numpy as np
import pytest
import soundfile as sf

from svara.data import decode_rows


def _wav(seconds=0.5, sr=16_000):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), dtype="float32"), sr, format="WAV")
    return buf.getvalue()


def test_collator_labels_have_english_prefix_and_masked_padding():
    from transformers import WhisperProcessor

    from svara.train import Collator

    proc = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    batch = Collator(proc, 448)(
        [
            {"array": np.zeros(16_000), "text": "track my order"},
            {"array": np.zeros(8_000), "text": "hi"},
        ]
    )
    labels = batch["labels"]
    tok = proc.tokenizer.convert_tokens_to_ids
    # model prepends <|startoftranscript|> itself, so labels start at the language token
    assert labels[0, 0] == tok("<|en|>") and labels[0, 1] == tok("<|transcribe|>")
    assert labels[0, 2] == tok("<|notimestamps|>")
    assert (labels[1] == -100).sum() > 0  # shorter text padded with -100, not pad ids
    assert labels[1][labels[1] != -100][-1] == proc.tokenizer.eos_token_id
    assert batch["input_features"].shape[-1] == 3000  # 30 s of log-mel frames


def test_corrupt_audio_is_skipped_but_more_than_1_percent_fails():
    good = [{"id": f"g{i}", "audio": _wav()} for i in range(199)]
    ok = decode_rows(good + [{"id": "bad", "audio": b"not a wav"}])  # 0.5% corrupt
    assert len(ok) == 199
    with pytest.raises(RuntimeError, match="corrupt"):
        decode_rows(good[:50] + [{"id": "bad", "audio": b"x"}])  # ~2% corrupt


def test_resamples_to_16k_mono():
    buf = io.BytesIO()
    sf.write(buf, np.zeros((44_100, 2), dtype="float32"), 44_100, format="WAV")
    (row,) = decode_rows([{"id": "st", "audio": buf.getvalue()}])
    assert row["array"].ndim == 1 and abs(len(row["array"]) - 16_000) <= 1
