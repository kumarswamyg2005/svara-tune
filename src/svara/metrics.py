"""The only WER/CER code in the project (invariant 4). Corpus-level: total errors / total words."""

import jiwer

from svara.normalize import normalize


def _prepare(refs, hyps, normalized):
    clean = normalize if normalized else (lambda s: " ".join((s or "").split()))
    r, h = [clean(x) for x in refs], [clean(x) for x in hyps]
    if len(r) != len(h):
        raise ValueError(f"{len(r)} references vs {len(h)} hypotheses")
    if any(not x for x in r):
        raise ValueError("empty reference after normalization; filter_clips should drop these")
    return r, h


def compute_wer(refs: list[str], hyps: list[str], normalized: bool = True) -> float:
    return jiwer.wer(*_prepare(refs, hyps, normalized))


def compute_cer(refs: list[str], hyps: list[str], normalized: bool = True) -> float:
    return jiwer.cer(*_prepare(refs, hyps, normalized))


def utterance_errors(ref: str, hyp: str, normalized: bool = True) -> dict:
    out = jiwer.process_words(*_prepare([ref], [hyp], normalized))
    return {
        "sub": out.substitutions,
        "del": out.deletions,
        "ins": out.insertions,
        "hits": out.hits,
        "n_ref": out.hits + out.substitutions + out.deletions,
    }
