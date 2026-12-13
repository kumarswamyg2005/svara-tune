"""Test 8: hallucination detector, and substitution pairs."""

from svara.errors import is_hallucination, substitution_pairs


def test_flags_repeated_4gram():
    ref = "add two packs to cart"
    hyp = "add two packs to cart add two packs to cart add two packs to cart"
    assert is_hallucination(ref, hyp)


def test_flags_3x_length():
    assert is_hallucination("track my order", "track my order and also show me nine other things")


def test_does_not_flag_normal_sentence():
    ref = "show boat airdopes under fifteen hundred rupees"
    assert not is_hallucination(ref, "show boat air dopes under 1500 rupees")


def test_substitution_pairs_counts_ref_to_hyp():
    pairs = substitution_pairs(
        ["track my meesho order", "meesho sale"], ["track my mesho order", "mesho sale"]
    )
    assert pairs[("meesho", "mesho")] == 2
