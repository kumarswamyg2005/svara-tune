"""Evaluate one model (optionally with a LoRA adapter) on one eval set.

Writes runs/<run_id>/results.json and predictions.jsonl. Everything needed to reproduce the
numbers goes into results.json (invariant 5).
"""

import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch

from svara.bootstrap import speaker_bootstrap
from svara.data import (
    LIBRISPEECH_REPO,
    LIBRISPEECH_REVISION,
    ROOT,
    SVARAH_REPO,
    SVARAH_REVISION,
    decode_rows,
    load_librispeech500,
    load_shopping_mini,
    load_split_rows,
)
from svara.decode import decode_config, decode_config_hash, transcribe
from svara.errors import is_hallucination
from svara.metrics import compute_cer, compute_wer, utterance_errors
from svara.policy import MAX_CLIP_SECONDS, SEED
from svara.split import file_sha256

SPLIT_FILE = ROOT / "data/splits/svarah_split_v1.json"
LS_IDS_FILE = ROOT / "data/splits/librispeech500_ids.json"
SHOPPING_MANIFEST = ROOT / "data/shopping_mini/manifest.jsonl"
EVAL_SETS = ("test", "val", "shopping_mini", "librispeech")
GROUP_FIELDS = ("gender", "primary_language", "age-group", "native_place_state")


def eval_settings(adapter: str | None = None) -> dict:
    """Everything that defines how a model is scored. Deliberately ignores `adapter`: baseline
    and fine-tuned runs must get identical settings (invariant 3)."""
    return {
        "decode_config": decode_config(),
        "decode_config_hash": decode_config_hash(),
        "normalizer": "transformers EnglishTextNormalizer + vendored whisper spelling map",
        "max_clip_seconds": MAX_CLIP_SECONDS,
    }


def _slug(s: str) -> str:
    return s.rstrip("/").replace("/", "-").replace(".", "-")


def run_id(eval_set: str, model_id: str, adapter: str | None) -> str:
    return "__".join([eval_set, _slug(model_id)] + ([_slug(adapter)] if adapter else []))


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True
        )
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except OSError:
        return "unknown"


def _adapter_version(adapter: str) -> str:
    """Hub commit for a hub id, sha256 of the weights for a local path."""
    p = Path(adapter)
    if p.exists():
        weights = p / "adapter_model.safetensors"
        return "sha256:" + hashlib.sha256(weights.read_bytes()).hexdigest()
    from huggingface_hub import HfApi

    return HfApi().model_info(adapter).sha


def load_eval_set(name: str, manifest: Path | None = None) -> tuple[list[dict], dict]:
    if name in ("test", "val"):
        rows = load_split_rows(name, SPLIT_FILE)
        src = {
            "dataset": SVARAH_REPO,
            "dataset_revision": SVARAH_REVISION,
            "split_sha256": file_sha256(SPLIT_FILE),
        }
    elif name == "librispeech":
        rows = load_librispeech500(LS_IDS_FILE)
        src = {
            "dataset": LIBRISPEECH_REPO,
            "dataset_revision": LIBRISPEECH_REVISION,
            "ids_sha256": file_sha256(LS_IDS_FILE),
        }
    elif name == "shopping_mini":
        manifest = Path(manifest or SHOPPING_MANIFEST)
        rows = load_shopping_mini(manifest)
        src = {
            "dataset": str(
                manifest.relative_to(ROOT) if manifest.is_relative_to(ROOT) else manifest
            ),
            "manifest_sha256": file_sha256(manifest),
            "dataset_revision": "manifest sha256 " + file_sha256(manifest)[:16],
        }
    else:
        raise ValueError(f"unknown eval set {name!r}; choose from {EVAL_SETS}")
    return rows, src


def load_model(model_id: str, adapter: str | None, device: str):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype)
    lora_params = 0
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        lora_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    return model.to(device).eval(), processor, lora_params


def evaluate(
    model_id,
    adapter=None,
    eval_set="test",
    batch_size=16,
    device=None,
    limit=None,
    manifest=None,
    out_root=ROOT / "runs",
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows, source = load_eval_set(eval_set, manifest)
    if limit:
        rows = rows[:limit]
    rows = decode_rows(rows)
    model, processor, lora_params = load_model(model_id, adapter, device)

    start = time.time()
    hyps = transcribe(model, processor, [r["array"] for r in rows], batch_size=batch_size)
    seconds = time.time() - start

    preds = []
    for r, hyp in zip(rows, hyps, strict=True):
        e = utterance_errors(r["text"], hyp)
        raw = utterance_errors(r["text"], hyp, normalized=False)
        preds.append(
            {
                "id": r["id"],
                "speaker": r["speaker"],
                "ref": r["text"],
                "hyp": hyp,
                **e,
                "errors": e["sub"] + e["del"] + e["ins"],
                "raw_errors": raw["sub"] + raw["del"] + raw["ins"],
                "raw_n_ref": raw["n_ref"],
                "hallucination": is_hallucination(r["text"], hyp),
                "duration": r["duration"],
                **{f: r[f] for f in GROUP_FIELDS if f in r},
            }
        )

    refs = [r["text"] for r in rows]
    wer, lo, hi = speaker_bootstrap(preds)
    rid = run_id(eval_set, model_id, adapter)
    results = {
        "run_id": rid,
        "eval_set": eval_set,
        "model_id": model_id,
        "adapter": adapter,
        "adapter_version": _adapter_version(adapter) if adapter else None,
        "params_trained": lora_params,
        "n_utterances": len(preds),
        "n_speakers": len({p["speaker"] for p in preds}),
        "hours": round(sum(p["duration"] for p in preds) / 3600, 3),
        "wer": wer,
        "wer_ci95": [lo, hi],
        "raw_wer": compute_wer(refs, hyps, normalized=False),
        "cer": compute_cer(refs, hyps),
        "n_hallucinations": sum(p["hallucination"] for p in preds),
        "decode_seconds": round(seconds, 1),
        **eval_settings(adapter),
        "provenance": {
            **source,
            "seed": SEED,
            "limit": limit,
            "device": torch.cuda.get_device_name() if device == "cuda" else device,
            "git_commit": _git_commit(),
            "versions": {
                "python": platform.python_version(),
                **{k: version(k) for k in ("torch", "transformers", "peft", "jiwer")},
            },
        },
    }
    out = Path(out_root) / rid
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    return results
