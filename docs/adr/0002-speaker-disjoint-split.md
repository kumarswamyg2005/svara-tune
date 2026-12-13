# ADR-0002: Speaker-disjoint split of Svarah

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Kumaraswamy

## Context

Svarah is published as a single evaluation split (~9.6 h, 117 speakers). To train on it we must
carve our own train/val/test. If the same speaker appears in train and test, the model can learn
that voice and the test WER measures memorisation, not accent generalisation. That is the first
thing a reviewer will check.

## Finding that shaped this decision

Svarah (revision `ebbf7777`) has **no speaker id column**. The filename ids
(`<id>_f<id>_chunk_N.wav`) are per recording: 2,938 distinct ids, about one clip each. The only
per-speaker signal is eight demographic fields: gender, age-group, primary_language,
native_place_state, native_place_district, highest_qualification, job_category,
occupation_domain. Together they give 115 unique combinations; the dataset card reports 117
speakers. So:

- At least two combinations contain two people. That is safe: those people stay in one split.
- Five pairs of combinations differ in exactly one field (e.g. the same Dogri speaker from Jammu
  listed once as "Graduate" and once as "Under Graduate Student"). These could be one person
  with inconsistent metadata, which would leak if the two landed in different splits.

**Pseudo-speaker key:** the eight-field combination, with combinations that differ in exactly one
field merged into one group (union-find), except where the differing field is gender. This gives
roughly 111 groups. Merging can only put more audio in the same split, never split a person, so
it errs on the side of no leakage. Remaining risk: one person whose metadata differs in two or
more fields. We judge that unlikely and state it as a limitation.

In the rest of this project "speaker" means this pseudo-speaker group.

## Decision

Split by speaker, 70/10/20 of speakers for train/val/test, seed 42, stratified by native
language (or region) so every accent group with at least 3 speakers has one in test. Write the
split to `data/splits/svarah_split_v1.json`, commit it, and have every script read that file.
Disjointness is asserted when the split is built and again on every load.

## Options Considered

### Option A: Speaker-disjoint, stratified by accent group (chosen)
| Dimension | Assessment |
|---|---|
| Complexity | Low: group by speaker, shuffle within stratum |
| Validity | Measures generalisation to unseen speakers |
| Statistical power | ~23 test speakers: wide CIs |

**Pros:** no voice leakage; accent groups represented in test.
**Cons:** small test set; utterance counts per split vary with speaker talkativeness.

### Option B: Random utterance split
**Pros:** more even split sizes, tighter-looking CIs.
**Cons:** voice leakage; WER is optimistic by an unknown amount. Rejected. It may be run once as
a clearly labelled side experiment to show the size of the leak.

### Option C: Train on other Indian-English data, test on all of Svarah
**Pros:** uses every Svarah speaker for testing.
**Cons:** needs another licensed, speaker-labelled Indian-English corpus and its download/cleaning
time. Out of scope for this week.

## Trade-off Analysis

We accept a small test set and wide CIs in exchange for a number that means what it says. The
speaker-level bootstrap (ADR-0003, invariant 7) makes the width visible.

## Consequences

- Easier: a reviewer can verify no leakage from one committed JSON file and one test.
- Harder: per-group breakdowns have few speakers; groups with < 3 test speakers are flagged.
- Revisit: k-fold over speakers if compute allows.

## Action Items
1. [ ] split.py: build, write, load, hash; disjointness asserted on load.
2. [ ] split.py: merge near-duplicate metadata tuples into pseudo-speakers.
3. [ ] tests: no overlap, determinism, every split non-empty, accent coverage in test.
