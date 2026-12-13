# ADR-0003: Fixed evaluation protocol: Whisper EnglishTextNormalizer + greedy decoding

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Kumaraswamy

## Context

WER depends heavily on text normalisation (casing, punctuation, "1500" vs "fifteen hundred",
British vs American spelling) and on decoding (beam size, timestamps, temperature fallback). If
the baseline and fine-tuned model are scored differently, the comparison is meaningless.

## Decision

- Normalise both references and hypotheses with Whisper's `EnglishTextNormalizer` from
  `transformers.models.whisper.english_normalizer`, through one function, `compute_wer()`.
- Decode with `language="en"`, `task="transcribe"`, `num_beams=1`, no timestamps, no temperature
  fallback, a fixed `max_new_tokens`. These come from one function, `decode_config()`; its
  sha256 is stored in every results JSON, and the report refuses to compare results with
  different hashes.
- Report raw (unnormalised) WER as a secondary column.

## Options Considered

### Option A: Whisper EnglishTextNormalizer + greedy (chosen)
**Pros:** the normalizer from the Whisper paper and the Open ASR Leaderboard, so numbers are
comparable with published ones; greedy is deterministic and fastest on a T4.
**Cons:** greedy is 0.2-0.5 WER points worse than beam search for both models; the normalizer
spells out or standardises numbers in ways that can hide number-format errors (documented in
tests/test_metrics.py).

### Option B: Beam search (5) + temperature fallback
**Pros:** slightly lower WER for both.
**Cons:** 3-5x slower evaluation; fallback adds randomness. The comparison is relative, so the
gain is not worth it.

### Option C: Simple lower-case + strip punctuation
**Pros:** transparent.
**Cons:** not comparable with any published Whisper number; penalises harmless spelling
variants.

## Trade-off Analysis

Comparability and determinism over a fraction of a WER point. Both models lose the same
fraction, so the before/after difference is unaffected.

## Consequences

- Easier: one hash proves two results used the same protocol.
- Harder: changing decoding means re-running every baseline.
- Revisit: report beam-5 numbers as a secondary table if time remains.

## Action Items
1. [ ] decode.py: `decode_config()` + `decode_config_hash()`.
2. [ ] metrics.py: `compute_wer()` with the normalizer, plus raw WER.
3. [ ] report.py: refuse mixed hashes.
