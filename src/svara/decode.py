"""One decoding setup for every model, baseline and fine-tuned alike (invariant 3, ADR-0003)."""

import hashlib
import json

import torch

from svara.policy import SAMPLE_RATE


def decode_config() -> dict:
    return {
        "language": "en",
        "task": "transcribe",
        "num_beams": 1,
        "do_sample": False,
        "return_timestamps": False,
        "max_new_tokens": 225,
        "sampling_rate": SAMPLE_RATE,
        "features": "model's own WhisperFeatureExtractor, padded to 30 s",
        "cuda_dtype": "float16",
    }


def decode_config_hash() -> str:
    return hashlib.sha256(json.dumps(decode_config(), sort_keys=True).encode()).hexdigest()[:16]


@torch.inference_mode()
def transcribe(model, processor, arrays: list, batch_size: int = 16) -> list[str]:
    """arrays: float32 mono 16 kHz numpy arrays. `model` may be a PeftModel."""
    cfg = decode_config()
    device = next(model.parameters()).device
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    texts = []
    for i in range(0, len(arrays), batch_size):
        feats = processor.feature_extractor(
            arrays[i : i + batch_size], sampling_rate=cfg["sampling_rate"], return_tensors="pt"
        ).input_features.to(device, dtype)
        ids = model.generate(
            input_features=feats,
            language=cfg["language"],
            task=cfg["task"],
            num_beams=cfg["num_beams"],
            do_sample=cfg["do_sample"],
            return_timestamps=cfg["return_timestamps"],
            max_new_tokens=cfg["max_new_tokens"],
        )
        texts += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
    return texts
