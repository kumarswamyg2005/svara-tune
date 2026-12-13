"""Evaluation and data policy. Every number in reports/RESULTS.md depends on these rules.

NON-NEGOTIABLE INVARIANTS (where each is enforced is listed after it)

1. No speaker appears in more than one of train / val / test.
   -> policy.assert_speaker_disjoint(), called when the split is built and every time it is
      loaded (split.load_split); tests/test_split.py.
2. The test split is never used for training, early stopping, checkpoint selection or
   hyperparameter choice. Checkpoint selection uses val only.
   -> train.py only ever loads "train" and "val"; it refuses split="test" (policy.TRAIN_SPLITS).
3. Baseline and fine-tuned models are evaluated with identical settings: language="en",
   task="transcribe", greedy decoding (num_beams=1), no timestamps, same max_new_tokens,
   same audio preprocessing. These live in ONE function, decode.decode_config(); both runs
   import it. Its hash is written into every results JSON.
   -> decode.py; tests/test_decode.py.
4. Every WER is computed on normalized text with the same normalizer, by the same function,
   metrics.compute_wer(). Raw (unnormalized) WER is also reported, secondary.
   -> metrics.py; tests/test_metrics.py.
5. Every reported number is reproducible: results JSON stores model id, adapter id/commit,
   dataset revision, split file hash, decode config hash, seed, library versions, and
   per-utterance predictions (predictions.jsonl).
   -> evaluate.py writes them; report.py refuses results missing any of them.
6. No result is dropped. Worse runs stay in the report. Qualitative examples are a seeded random
   sample plus the worst 5 and best 5 by WER change, never hand-picked.
   -> report.py.
7. Uncertainty is reported: 95% CIs from a speaker-level bootstrap (1000 resamples). A WER drop
   whose CI includes zero is described as "not significant", in those words.
   -> bootstrap.py; tests/test_bootstrap.py.
8. No secrets in the repo. HF_TOKEN only from the environment (or the HF CLI login cache).
   .env is in .gitignore.
9. Clips > 30 s are filtered identically for every model, before any evaluation.
   -> data.filter_clips(), used by both training and evaluation; tests/test_filter.py.
"""

SEED = 42
SAMPLE_RATE = 16_000
MAX_CLIP_SECONDS = 30.0
BOOTSTRAP_RESAMPLES = 1000
CI_LEVEL = 0.95
SPLIT_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
TRAIN_SPLITS = frozenset({"train", "val"})  # invariant 2: the only splits training may touch


class PolicyViolation(RuntimeError):
    """Raised when an invariant above would be broken. Never caught inside this package."""


def assert_speaker_disjoint(splits: dict[str, list[str]]) -> None:
    """Invariant 1. `splits` maps split name -> list of speaker ids."""
    seen: dict[str, str] = {}
    for name, speakers in splits.items():
        for spk in speakers:
            if spk in seen and seen[spk] != name:
                raise PolicyViolation(
                    f"speaker {spk!r} is in both {seen[spk]!r} and {name!r}; refusing to continue"
                )
            seen[spk] = name


def assert_train_split(name: str) -> None:
    """Invariant 2."""
    if name not in TRAIN_SPLITS:
        allowed = sorted(TRAIN_SPLITS)
        raise PolicyViolation(f"training code asked for split {name!r}; allowed: {allowed}")
