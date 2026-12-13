# Architecture

svara-tune is a batch pipeline, not a service. Four commands, each reading files the previous
one wrote. There is no database and no server except the demo.

## Requirements

- Functional: build a speaker-disjoint split of Svarah; measure stock Whisper WER; fine-tune
  whisper-small with LoRA; measure the fine-tuned WER under the same protocol; write a report.
- Non-functional: every number reproducible from the repo plus public data; training fits a
  free 16 GB T4 in a Kaggle session (< 9 h); evaluation of the full test split runs in < 30 min
  on a T4.
- Constraints: one person, one week, free compute. Reviewers are ML engineers looking for
  leakage and unfair comparisons.

## Data flow

```
 ai4bharat/Svarah (HF, gated, single "test" split, ~9.6 h, 117 speakers)
        |
        | data.load_svarah()      decode with soundfile, resample to 16 kHz mono (librosa)
        | data.filter_clips()     drop > 30 s and empty transcripts, log counts      [inv 9]
        v
 scripts/make_split.py  -> split.make_split()  group by speaker, stratify by accent group,
        |                                       70/10/20, seed 42                    [inv 1]
        v
 data/splits/svarah_split_v1.json   (committed; speaker ids, utterance counts, hours)
        |
        | split.load_split()  re-checks disjointness, returns sha256 of the file      [inv 1,5]
        +-------------------------------+-------------------------------------------+
        v                               v                                           v
 scripts/train.py                scripts/evaluate.py  (baseline: --model only)   other eval sets
  train.py: Seq2SeqTrainer+PEFT   evaluate.py: decode.transcribe(decode_config())  shopping_mini,
  reads train + val only [inv 2]   metrics.compute_wer()               [inv 3,4]   librispeech-500
  best ckpt chosen on val WER      writes runs/<id>/results.json + predictions.jsonl [inv 5]
        |                               ^
        | runs/<id>/adapter/ (best val) |  (--adapter <path|hub id>)
        +-------------------------------+
                                        |
                                        v
 scripts/report.py -> report.py: groups results by decode_config hash  [inv 3]
                      bootstrap.speaker_bootstrap() 95% CI            [inv 7]
                      errors.py: substitutions, hallucinations
                      seeded random + worst/best-5 examples           [inv 6]
                      -> reports/RESULTS.md, reports/figures/*.png|svg
```

## Modules (`src/svara/`)

| Module | Job | Notes |
|---|---|---|
| policy.py | The nine invariants, shared constants, `assert_speaker_disjoint` | Imported everywhere; no logic beyond asserts |
| data.py | Load Svarah / shopping-mini / LibriSpeech-500, decode, resample, filter | Audio column cast to `decode=False`; we decode bytes ourselves so the datasets version can't change preprocessing |
| split.py | Build, write, load and hash the speaker split | The only place speakers are assigned |
| normalize.py | Wraps Whisper's `EnglishTextNormalizer` | One instance, used for refs and hyps alike |
| metrics.py | `compute_wer()`, `compute_cer()`, per-utterance error counts | jiwer underneath |
| decode.py | `decode_config()`, its hash, `transcribe()` | Baseline and fine-tuned share this code path |
| bootstrap.py | Speaker-level bootstrap of WER and of paired WER difference | Resamples speakers, not utterances |
| errors.py | Substitution pairs, ins/del counts, hallucination detector | |
| train.py | Seq2SeqTrainer + LoRA, val-WER checkpoint selection, CSV log | Refuses any split outside train/val |
| evaluate.py | Run one model on one eval set, write results + predictions | |
| report.py | Aggregate results into RESULTS.md and charts | Refuses mixed decode-config hashes |

`scripts/*.py` are thin argparse wrappers. Notebooks only clone the repo and call scripts.

## Files as the interface

| File | Written by | Read by | Contents |
|---|---|---|---|
| data/splits/svarah_split_v1.json | make_split | everything | speakers per split, counts, hours, seed, dataset revision |
| data/splits/librispeech500_ids.json | make_split | evaluate | 500 fixed utterance ids |
| runs/&lt;id&gt;/train_log.csv | train | report | step, train loss, val loss, val WER |
| runs/&lt;id&gt;/results.json | evaluate | report | WER/CER, provenance (inv 5), decode hash |
| runs/&lt;id&gt;/predictions.jsonl | evaluate | report | utt id, speaker, ref, hyp, per-utt errors, metadata |

`run_id` = `<eval_set>__<model-slug>[__<adapter-slug>]`, so a rerun overwrites its own result
rather than creating a second, competing one.

## Where each invariant is enforced

| # | Rule | Enforced in | Tested in |
|---|---|---|---|
| 1 | Speaker-disjoint splits | `policy.assert_speaker_disjoint` in `split.make_split` and `split.load_split` | test_split.py |
| 2 | Test never touches training | `policy.assert_train_split` in `train.py` | test_split.py |
| 3 | Identical decoding | `decode.decode_config()` only source; hash in results; `report.py` groups by hash | test_decode.py, test_report.py |
| 4 | Same normalizer, same WER function | `metrics.compute_wer` is the only WER code | test_metrics.py |
| 5 | Provenance in every result | `evaluate.py` writes it; `report.py` requires the keys | test_report.py |
| 6 | No dropped results, no cherry-picking | `report.py` includes every results.json; examples are seeded | test_report.py |
| 7 | Speaker-bootstrap CIs, "not significant" wording | `bootstrap.py`, `report.py` | test_bootstrap.py |
| 8 | No secrets | token read only by huggingface_hub from env/login cache; `.env` ignored | manual `git log -p` check |
| 9 | > 30 s clips filtered for all models | `data.filter_clips` called inside every loader | test_filter.py |

## Failure behaviour

- Missing token / terms not accepted: `data.load_svarah` catches the gated-repo error and exits
  with one line saying what to do.
- No speaker column in Svarah: `split.make_split` stops; the project cannot proceed.
- Speaker overlap: `PolicyViolation`, never caught.
- CUDA OOM in training: caught once, prints current batch size and the halved-batch /
  doubled-accumulation suggestion, re-raises. Hyperparameters are never changed silently.
- Corrupt audio: skipped and logged; the loader fails if more than 1% of a split is corrupt.

## Trade-offs

- **Files over a tracker (W&B/MLflow).** Fewer moving parts and reviewers can read everything
  in the repo. Cost: no live dashboards. Fine at this scale.
- **Decoding audio ourselves instead of via `datasets.Audio`.** One more function, but audio
  preprocessing can't drift between library versions or between baseline and fine-tuned runs.
- **One split, one seed.** With 117 speakers the test set is ~23 speakers, so CIs will be wide.
  The bootstrap makes that visible instead of hiding it. A second seed is a stretch goal.

## What to revisit with more data

- Several random speaker splits (cross-validation over speakers) instead of one.
- Streaming data loading if the corpus no longer fits on a Kaggle disk.
- An experiment tracker once there are more than a handful of runs.
