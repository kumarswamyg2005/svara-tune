"""Speaker-level bootstrap CIs (invariant 7). Speakers are resampled, not utterances, because
utterances from one speaker are correlated; resampling utterances would make CIs too narrow."""

import numpy as np

from svara.policy import BOOTSTRAP_RESAMPLES, CI_LEVEL, SEED


def _per_speaker(utts, speakers=None):
    speakers = speakers or sorted({u["speaker"] for u in utts})
    pos = {s: i for i, s in enumerate(speakers)}
    errs, words = np.zeros(len(speakers)), np.zeros(len(speakers))
    for u in utts:
        errs[pos[u["speaker"]]] += u["errors"]
        words[pos[u["speaker"]]] += u["n_ref"]
    return speakers, errs, words


def _draws(n_speakers, n_resamples, seed):
    return np.random.default_rng(seed).integers(0, n_speakers, size=(n_resamples, n_speakers))


def _interval(samples, level):
    lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def speaker_bootstrap(utts, n_resamples=BOOTSTRAP_RESAMPLES, seed=SEED, level=CI_LEVEL):
    """utts: dicts with speaker, errors, n_ref. Returns (wer, lo, hi) as fractions."""
    _, e, n = _per_speaker(utts)
    idx = _draws(len(e), n_resamples, seed)
    return float(e.sum() / n.sum()), *_interval(e[idx].sum(1) / n[idx].sum(1), level)


def paired_bootstrap(base, ours, n_resamples=BOOTSTRAP_RESAMPLES, seed=SEED, level=CI_LEVEL):
    """CI of WER(ours) - WER(base) on the same resampled speakers. Negative = ours better."""
    if sorted(u["id"] for u in base) != sorted(u["id"] for u in ours):
        raise ValueError("paired bootstrap needs both systems scored on the same utterances")
    speakers, eb, n = _per_speaker(base)
    _, eo, _ = _per_speaker(ours, speakers)
    idx = _draws(len(speakers), n_resamples, seed)
    wb, wo = eb[idx].sum(1) / n[idx].sum(1), eo[idx].sum(1) / n[idx].sum(1)
    base_wer, ours_wer = eb.sum() / n.sum(), eo.sum() / n.sum()
    lo, hi = _interval(wo - wb, level)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (wo - wb) / wb
    rel = rel[np.isfinite(rel)]  # resamples where stock WER is 0 have no relative change
    rel_lo, rel_hi = _interval(rel, level) if rel.size else (float("nan"), float("nan"))
    return {
        "base_wer": float(base_wer),
        "ours_wer": float(ours_wer),
        "delta": float(ours_wer - base_wer),
        "delta_lo": lo,
        "delta_hi": hi,
        "rel_delta": float((ours_wer - base_wer) / base_wer) if base_wer else float("nan"),
        "rel_lo": rel_lo,
        "rel_hi": rel_hi,
        "significant": not (lo <= 0 <= hi),
        "n_speakers": len(speakers),
    }
