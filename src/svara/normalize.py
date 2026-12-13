"""Whisper's EnglishTextNormalizer, the one normalizer used for every WER (invariant 4).

The British->American spelling map is vendored from openai/whisper-small's normalizer.json
(english_spelling.json) so normalization never depends on a network call.
"""

import json
from functools import cache
from pathlib import Path

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer


@cache
def _normalizer() -> EnglishTextNormalizer:
    mapping = json.loads((Path(__file__).parent / "english_spelling.json").read_text())
    return EnglishTextNormalizer(mapping)


def normalize(text: str | None) -> str:
    return _normalizer()(text or "").strip()
