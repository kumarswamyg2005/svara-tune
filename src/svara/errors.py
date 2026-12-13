"""Error analysis: substitution pairs and a hallucination detector."""

from collections import Counter

import jiwer

from svara.normalize import normalize


def substitution_pairs(refs: list[str], hyps: list[str]) -> Counter:
    """Counter of (reference word, hypothesis word) substitutions, on normalized text."""
    r, h = [normalize(x) for x in refs], [normalize(x) for x in hyps]
    out = jiwer.process_words(r, h)
    pairs = Counter()
    for ref_words, hyp_words, chunks in zip(
        out.references, out.hypotheses, out.alignments, strict=True
    ):
        for c in chunks:
            if c.type == "substitute":
                ref_span = ref_words[c.ref_start_idx : c.ref_end_idx]
                hyp_span = hyp_words[c.hyp_start_idx : c.hyp_end_idx]
                pairs.update(zip(ref_span, hyp_span, strict=True))
    return pairs


def is_hallucination(ref: str, hyp: str) -> bool:
    """Output more than 2x the reference length, or any 4-gram occurring 3+ times."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    if len(h) > 2 * max(len(r), 1):
        return True
    grams = Counter(tuple(h[i : i + 4]) for i in range(len(h) - 3))
    return any(c >= 3 for c in grams.values())
