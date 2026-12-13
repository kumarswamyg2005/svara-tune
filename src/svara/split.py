"""Build, write, load and hash the pseudo-speaker split (invariant 1, ADR-0002)."""

import hashlib
import itertools
import json
import random
from pathlib import Path

from svara.policy import SEED, SPLIT_FRACTIONS, assert_speaker_disjoint


def merge_near_duplicates(tuples: list[tuple], gender_index: int) -> dict[tuple, str]:
    """Group metadata tuples that differ in exactly one field (not gender), transitively.
    Returns tuple -> pseudo-speaker id, independent of input order."""
    tuples = sorted(set(tuples))
    parent = {t: t for t in tuples}

    def root(t):
        while parent[t] != t:
            t = parent[t]
        return t

    for a, b in itertools.combinations(tuples, 2):
        diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diff) == 1 and diff[0] != gender_index:
            parent[root(b)] = root(a)
    groups: dict[tuple, list[tuple]] = {}
    for t in tuples:
        groups.setdefault(root(t), []).append(t)
    ids = {}
    for members in groups.values():
        digest = hashlib.sha1("||".join("|".join(m) for m in members).encode()).hexdigest()
        for m in members:
            ids[m] = f"spk_{digest[:8]}"
    return ids


def make_split(speakers: dict[str, str], seed: int = SEED) -> dict[str, list[str]]:
    """speakers: speaker id -> stratum (native language). Within each stratum (shuffled):
    test gets 20%, at least 1 if the stratum has >= 3 speakers. Val gets 10% of all speakers,
    shared across strata by largest remainder so small strata don't each round up to one.
    Every stratum keeps at least one training speaker. The rest is train."""
    rng = random.Random(seed)
    strata = {}
    for g in sorted(set(speakers.values())):
        ids = sorted(s for s, x in speakers.items() if x == g)
        rng.shuffle(ids)
        strata[g] = ids
    n_test = {
        g: max(1, int(len(v) * SPLIT_FRACTIONS["test"] + 0.5)) if len(v) >= 3 else 0
        for g, v in strata.items()
    }
    room = {g: max(0, len(v) - n_test[g] - 1) for g, v in strata.items()}
    want = {g: len(v) * SPLIT_FRACTIONS["val"] for g, v in strata.items()}
    n_val = {g: min(room[g], int(want[g])) for g in strata}
    left = int(len(speakers) * SPLIT_FRACTIONS["val"] + 0.5) - sum(n_val.values())
    ties = {g: rng.random() for g in strata}
    for g in sorted(strata, key=lambda g: (int(want[g]) - want[g], ties[g])):
        if left > 0 and n_val[g] < room[g]:
            n_val[g] += 1
            left -= 1
    split = {"train": [], "val": [], "test": []}
    for g, ids in strata.items():
        t, v = n_test[g], n_val[g]
        split["test"] += ids[:t]
        split["val"] += ids[t : t + v]
        split["train"] += ids[t + v :]
    split = {k: sorted(v) for k, v in split.items()}
    assert_speaker_disjoint(split)
    return split


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split(path: Path) -> tuple[dict[str, list[str]], str]:
    """Returns ({split: [speaker ids]}, sha256 of the file). Re-checks disjointness."""
    data = json.loads(Path(path).read_text())
    splits = {k: v["speakers"] for k, v in data["splits"].items()}
    assert_speaker_disjoint(splits)
    return splits, file_sha256(path)
