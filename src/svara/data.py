"""Load and filter audio data. Every model sees exactly the same clips (invariant 9).

Svarah is read straight from its parquet files at a pinned revision and decoded with soundfile,
so audio preprocessing can't drift with the `datasets` version.
"""

import io
import json
import logging
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from svara.normalize import normalize
from svara.policy import MAX_CLIP_SECONDS, SAMPLE_RATE

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
SVARAH_REPO = "ai4bharat/Svarah"
SVARAH_REVISION = "ebbf7777fe771490696a3f7b007097606fa8c924"
SVARAH_FILES = [f"data/test-0000{i}-of-00003.parquet" for i in range(3)]
LIBRISPEECH_REPO = "openslr/librispeech_asr"
LIBRISPEECH_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
LIBRISPEECH_FILE = "clean/test/0000.parquet"
# The 8 per-speaker fields; their combination is the pseudo-speaker key (ADR-0002).
META_FIELDS = [
    "gender",
    "age-group",
    "primary_language",
    "native_place_state",
    "native_place_district",
    "highest_qualification",
    "job_category",
    "occupation_domain",
]
MAX_CORRUPT_FRACTION = 0.01


def _download(repo: str, filename: str, revision: str) -> str:
    try:
        return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    except GatedRepoError:
        sys.exit(
            f"Access to {repo} denied. Accept its terms at https://huggingface.co/datasets/{repo} "
            "and set HF_TOKEN (or run `huggingface-cli login`)."
        )
    except HfHubHTTPError as e:
        if e.response is not None and e.response.status_code in (401, 403):
            sys.exit(f"HF_TOKEN missing or invalid for {repo}. Set HF_TOKEN and accept the terms.")
        raise


def filter_clips(rows: list[dict], max_seconds: float = MAX_CLIP_SECONDS):
    """Drop clips longer than Whisper's 30 s window and clips whose transcript is empty after
    normalization (e.g. "Hmm"). Returns (kept_rows, counts)."""
    too_long = sum(r["duration"] > max_seconds for r in rows)
    empty = sum(r["duration"] <= max_seconds and not normalize(r["text"]) for r in rows)
    kept = [r for r in rows if r["duration"] <= max_seconds and normalize(r["text"])]
    counts = {"input": len(rows), "too_long": too_long, "empty_text": empty, "kept": len(kept)}
    log.info("filter: input=%d too_long=%d empty_text=%d kept=%d", *counts.values())
    return kept, counts


def load_svarah(with_audio: bool = True) -> pd.DataFrame:
    """All Svarah rows: id, text, duration, the 8 metadata fields, and audio bytes."""
    cols = ["audio_filepath", "duration", "text", *META_FIELDS]
    frames = [
        pd.read_parquet(_download(SVARAH_REPO, f, SVARAH_REVISION), columns=cols)
        for f in SVARAH_FILES
    ]
    df = pd.concat(frames, ignore_index=True)
    df["id"] = df["audio_filepath"].map(lambda a: Path(a["path"]).stem)
    df["audio"] = df["audio_filepath"].map(lambda a: a["bytes"]) if with_audio else None
    df["metakey"] = df[META_FIELDS].astype(str).agg("|".join, axis=1)
    return df.drop(columns="audio_filepath")


def load_split_rows(split_name: str, split_file: Path) -> list[dict]:
    """Filtered Svarah rows of one split, each tagged with its pseudo-speaker id."""
    from svara.split import load_split

    splits, _ = load_split(split_file)
    speaker_of = {
        member: spk
        for spk, m in json.loads(Path(split_file).read_text())["speakers"].items()
        for member in m["members"]
    }
    df = load_svarah()
    df["speaker"] = df["metakey"].map(speaker_of)
    if df["speaker"].isna().any():
        raise RuntimeError("Svarah rows with metadata not in the split file; wrong revision?")
    wanted = set(splits[split_name])
    rows = df[df["speaker"].isin(wanted)].to_dict("records")
    kept, _ = filter_clips(rows)
    return kept


def load_librispeech500(ids_file: Path) -> list[dict]:
    ids = json.loads(Path(ids_file).read_text())["ids"]
    df = pd.read_parquet(_download(LIBRISPEECH_REPO, LIBRISPEECH_FILE, LIBRISPEECH_REVISION))
    df = df[df["id"].isin(set(ids))]
    rows = [
        {
            "id": r["id"],
            "speaker": str(r["speaker_id"]),
            "text": r["text"],
            "audio": r["audio"]["bytes"],
            "duration": sf.info(io.BytesIO(r["audio"]["bytes"])).duration,
        }
        for r in df.to_dict("records")
    ]
    kept, _ = filter_clips(rows)
    return kept


def load_shopping_mini(manifest: Path) -> list[dict]:
    rows = []
    for line in Path(manifest).read_text().splitlines():
        m = json.loads(line)
        audio = (Path(manifest).parent / m["path"]).read_bytes()
        rows.append(
            {
                "id": Path(m["path"]).stem,
                "speaker": m["speaker"],
                "text": m["text"],
                "audio": audio,
                "duration": sf.info(io.BytesIO(audio)).duration,
            }
        )
    kept, _ = filter_clips(rows)
    return kept


def decode_audio(audio_bytes: bytes) -> tuple[np.ndarray, bool]:
    """Bytes -> float32 mono at 16 kHz. Returns (audio, was_resampled_or_downmixed)."""
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    changed = wav.shape[1] != 1 or sr != SAMPLE_RATE
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return wav.astype(np.float32), changed


def decode_rows(rows: list[dict]) -> list[dict]:
    """Decode every row's audio. Corrupt files are skipped and logged; more than 1% corrupt
    fails the whole split."""
    out, corrupt, changed = [], [], 0
    for r in rows:
        try:
            wav, was_changed = decode_audio(r["audio"])
        except Exception as e:  # noqa: BLE001 - any decode failure counts as corrupt
            log.warning("corrupt audio, skipped: %s (%s)", r["id"], e)
            corrupt.append(r["id"])
            continue
        changed += was_changed
        out.append({**r, "array": wav})
    if changed:
        log.info("resampled or downmixed %d of %d clips to 16 kHz mono", changed, len(rows))
    if rows and len(corrupt) / len(rows) > MAX_CORRUPT_FRACTION:
        raise RuntimeError(f"{len(corrupt)}/{len(rows)} clips corrupt (> 1%): {corrupt[:10]}")
    return out
