"""Tests 1 and 2: speaker-disjoint split, determinism, coverage, and the committed split hash."""

import json
from pathlib import Path

import pytest
from svara.split import file_sha256, load_split, make_split, merge_near_duplicates

from svara.policy import PolicyViolation, assert_speaker_disjoint, assert_train_split

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "data/splits/svarah_split_v1.json"

# 60 synthetic speakers over 6 accent groups of uneven size; "Sindhi" has only 2.
SIZES = {"Tamil": 15, "Kannada": 12, "Hindi": 10, "Bodo": 8, "Konkani": 3, "Sindhi": 2}
SPEAKERS = {f"{lang}_{i}": lang for lang, n in SIZES.items() for i in range(n)}
SPEAKERS.update({f"Assamese_{i}": "Assamese" for i in range(10)})


def test_no_speaker_overlap():
    split = make_split(SPEAKERS, seed=42)
    assert_speaker_disjoint(split)
    sets = [set(v) for v in split.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set().union(*sets) == set(SPEAKERS)


def test_split_is_deterministic_and_input_order_free():
    a = make_split(SPEAKERS, seed=42)
    b = make_split(dict(reversed(list(SPEAKERS.items()))), seed=42)
    assert a == b
    assert make_split(SPEAKERS, seed=7) != a


def test_every_split_non_empty_and_roughly_70_10_20():
    split = make_split(SPEAKERS, seed=42)
    n = len(SPEAKERS)
    for name, frac in {"train": 0.7, "val": 0.1, "test": 0.2}.items():
        assert len(split[name]) > 0
        assert abs(len(split[name]) / n - frac) < 0.08, (name, len(split[name]))


def test_test_covers_every_group_with_3_or_more_speakers():
    split = make_split(SPEAKERS, seed=42)
    test_groups = {SPEAKERS[s] for s in split["test"]}
    big = {g for g in set(SPEAKERS.values()) if list(SPEAKERS.values()).count(g) >= 3}
    assert big <= test_groups


def test_overlap_raises():
    with pytest.raises(PolicyViolation):
        assert_speaker_disjoint({"train": ["a", "b"], "test": ["b"]})


def test_training_refuses_test_split():
    assert_train_split("train")
    assert_train_split("val")
    with pytest.raises(PolicyViolation):
        assert_train_split("test")


def test_merge_near_duplicates_groups_one_field_differences_but_not_gender():
    a = ("Male", "18-30", "Dogri", "Jammu Kashmir", "Jammu", "Graduate", "Other", "Edu")
    a2 = ("Male", "18-30", "Dogri", "Jammu Kashmir", "Jammu", "Under Graduate", "Other", "Edu")
    a3 = ("Male", "18-30", "Dogri", "Jammu Kashmir", "Jammu", "Under Graduate", "Full", "Edu")
    f = ("Female", "18-30", "Dogri", "Jammu Kashmir", "Jammu", "Graduate", "Other", "Edu")
    far = ("Male", "45-60", "Tamil", "Tamil Nadu", "Chennai", "Graduate", "Other", "Tech")
    ids = merge_near_duplicates([a, a2, a3, f, far], gender_index=0)
    assert ids[a] == ids[a2] == ids[a3]  # chained one-field differences end in one group
    assert ids[f] != ids[a]  # differs only in gender: two people
    assert ids[far] != ids[a]
    assert ids == merge_near_duplicates([far, f, a3, a2, a], gender_index=0)  # order-free


# --- the committed split file (test 1 on real data, test 2) ---------------------------------

needs_split = pytest.mark.skipif(not SPLIT_FILE.exists(), reason="split not built yet (step 4)")


@needs_split
def test_committed_split_is_disjoint_and_covers_groups():
    split, _ = load_split(SPLIT_FILE)  # load_split asserts disjointness itself
    meta = json.loads(SPLIT_FILE.read_text())["speakers"]
    groups = [m["language"] for m in meta.values()]
    big = {g for g in set(groups) if groups.count(g) >= 3}
    assert big <= {meta[s]["language"] for s in split["test"]}
    assert all(len(v) > 0 for v in split.values())


@needs_split
def test_results_record_the_committed_split_hash():
    expected = file_sha256(SPLIT_FILE)
    results = [
        r
        for p in sorted((ROOT / "runs").glob("*/results.json"))
        if (r := json.loads(p.read_text()))["eval_set"] in ("test", "val")
    ]
    for r in results:
        assert r["provenance"]["split_sha256"] == expected, r["run_id"]
