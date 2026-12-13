"""Evaluate one model (optionally with a LoRA adapter) on one eval set."""

from svara.decode import decode_config, decode_config_hash
from svara.policy import MAX_CLIP_SECONDS


def eval_settings(adapter: str | None = None) -> dict:
    """Everything that defines how a model is scored. Deliberately ignores `adapter`: baseline
    and fine-tuned runs must get identical settings (invariant 3)."""
    return {
        "decode_config": decode_config(),
        "decode_config_hash": decode_config_hash(),
        "normalizer": "transformers EnglishTextNormalizer + vendored whisper spelling map",
        "max_clip_seconds": MAX_CLIP_SECONDS,
    }
