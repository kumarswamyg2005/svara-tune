"""Tests 3 and 4: compute_wer() vs jiwer, and normalizer behaviour.

Whisper's EnglishTextNormalizer, as documented by these fixtures:
- lower-cases and strips punctuation;
- turns spelled-out numbers into digits: "fifteen hundred" -> "1500", "twenty-one" -> "21";
- drops thousands separators and the rupee sign: "₹1,500" -> "1500";
- expands "'s" to " is": "Haldiram's" -> "haldiram is" (on both sides, so it cancels out);
- removes fillers: "Hmm" -> "", "Um, okay." -> "okay";
- maps British to American spelling: "colour" -> "color".
"""

import jiwer
import pytest

from svara.metrics import compute_wer, utterance_errors
from svara.normalize import normalize

FIXTURES = [  # (reference, hypothesis, expected normalized WER)
    ("Track my Meesho order.", "track my meesho order", 0.0),  # case + punctuation
    (
        "Show Boat Airdopes under 1500 rupees",
        "show boat airdopes under fifteen hundred rupees",
        0.0,
    ),
    ("Show Boat Airdopes under ₹1,500", "show boat airdopes under 1500", 0.0),
    ("add two packs of Haldiram's aloo bhujia", "add 2 packs of haldirams aloo bhujia", 2 / 8),
    ("The colour is grey", "the color is gray", 0.0),
    ("track my meesho order", "", 1.0),  # empty hypothesis: all deletions
    ("track my order", "track my meesho order", 1 / 3),  # one insertion
    ("track my meesho order", "track my mesho order", 1 / 4),  # one substitution
    ("Um, okay. Show my cart", "okay show my cart", 0.0),  # filler removed
    ("open the app", "open app now please", 3 / 3),  # 1 deletion + 2 insertions
]


@pytest.mark.parametrize("ref,hyp,expected", FIXTURES)
def test_compute_wer_matches_jiwer_on_normalized_text(ref, hyp, expected):
    got = compute_wer([ref], [hyp])
    assert got == pytest.approx(expected)
    assert got == pytest.approx(jiwer.wer(normalize(ref), normalize(hyp) or ""))


def test_corpus_wer_is_total_errors_over_total_words_not_mean_of_utterances():
    refs = ["a b c d", "e f"]
    hyps = ["a b c d", "x y"]
    assert compute_wer(refs, hyps) == pytest.approx(2 / 6)


def test_raw_wer_does_not_normalize():
    assert compute_wer(["Track my order."], ["track my order"], normalized=False) > 0
    assert compute_wer(["Track my order."], ["track my order"]) == 0


def test_empty_reference_after_normalization_is_rejected():
    with pytest.raises(ValueError):
        compute_wer(["Hmm"], ["hmm"])


def test_normalizer_is_deterministic_and_applied_to_both_sides():
    s = "Mr. Sharma paid ₹1,500 for twenty-one items."
    assert normalize(s) == normalize(s) == "mister sharma paid 1500 for 21 items"
    e = utterance_errors("Twenty-one items.", "21 items")
    assert (e["sub"], e["del"], e["ins"], e["n_ref"]) == (0, 0, 0, 2)
