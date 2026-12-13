"""Test 7: speaker-level bootstrap CIs."""

from svara.bootstrap import paired_bootstrap, speaker_bootstrap


def _utts(errors_by_speaker):
    return [
        {"id": f"{s}-{i}", "speaker": s, "errors": e, "n_ref": 10}
        for s, errs in errors_by_speaker.items()
        for i, e in enumerate(errs)
    ]


BASE = _utts({f"s{k}": [k % 4, (k * 3) % 5, 2] for k in range(20)})


def test_identical_systems_ci_contains_zero():
    d = paired_bootstrap(BASE, BASE, n_resamples=1000, seed=42)
    assert d["delta_lo"] <= 0 <= d["delta_hi"]
    assert d["significant"] is False


def test_perfect_system_ci_excludes_zero():
    perfect = [dict(u, errors=0) for u in BASE]
    d = paired_bootstrap(BASE, perfect, n_resamples=1000, seed=42)
    assert d["delta_hi"] < 0  # ours - baseline, negative = better
    assert d["significant"] is True


def test_single_system_ci_brackets_point_estimate_and_is_seeded():
    wer, lo, hi = speaker_bootstrap(BASE, n_resamples=1000, seed=42)
    assert lo <= wer <= hi
    assert (wer, lo, hi) == speaker_bootstrap(BASE, n_resamples=1000, seed=42)


def test_paired_bootstrap_requires_same_utterances():
    import pytest

    with pytest.raises(ValueError):
        paired_bootstrap(BASE, BASE[:-1], n_resamples=10, seed=42)
