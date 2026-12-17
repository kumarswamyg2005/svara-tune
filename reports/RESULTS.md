# Results: whisper-small + LoRA on Indian-accented English

Every number below is produced by `uv run python scripts/report.py` from the committed
`runs/*/results.json` and `predictions.jsonl` files. All runs used the same decoding
(config hash `0bfc9499a97ac277`: English, transcribe, greedy, no timestamps,
max 225 new tokens), the same Whisper `EnglishTextNormalizer`, and the same clips. All models
were run on a Kaggle Tesla T4 in fp16 (git commit `c327704`).
The results are stamped `-dirty` because the commit check at the time also counted the run's own untracked output files in `runs/`; it now ignores untracked files.

## Summary

On 21 held-out speaker groups (1227 clips, 1.814 h) of
Svarah, WER went from **10.5% to 9.3%**, a change of
-1.2 pts (95% CI -6.7 pts to +2.7 pts).
**This drop is not significant.** On the validation speakers, which were used to choose the
checkpoint, the drop is larger and does not cross zero. General English got worse: LibriSpeech
WER rose from 2.9% to
4.0%. Stock whisper-large-v3-turbo, a model about
3x larger, scores 7.2% on the same test set.

The test CI is wide partly because of a few clips where a model got stuck repeating itself;
see [Repetition loops](#repetition-loops-dominate-the-test-uncertainty).

## 1. Headline

| Model | Svarah test WER (95% CI) | Shopping-mini WER | LibriSpeech-500 WER | Params trained |
| --- | ---: | ---: | ---: | ---: |
| whisper-small, zero-shot | 10.5% (7.1%–15.1%) | not recorded | 2.9% (2.3%–3.6%) | 0 |
| whisper-large-v3-turbo, zero-shot | 7.2% (5.8%–9.0%) | not recorded | 1.8% (1.4%–2.3%) | 0 |
| **whisper-small + LoRA (ours)** | 9.3% (5.7%–14.0%) | not recorded | 4.0% (3.4%–4.7%) | 13.0M (5.1%) |

Shopping-mini (40–80 clips of shopping queries with Indian brand names) was not recorded in
time, so that column is empty rather than estimated.

![WER change with 95% CIs](figures/ci_wer_change.png)

## 2. Change relative to the references

| Comparison | Reference WER | Ours WER | Change (95% CI) | Relative change (95% CI) | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| test: ours vs stock small | 10.5% | 9.3% | -1.2 pts (-6.7 pts to +2.7 pts) | -11.9% (-49.3% to +27.9%) | not significant |
| test: ours vs large-v3-turbo | 7.2% | 9.3% | +2.0 pts (-1.0 pts to +5.3 pts) | +28.1% (-14.1% to +63.4%) | not significant |
| val: ours vs stock small * | 10.0% | 6.1% | -3.9 pts (-8.5 pts to -1.4 pts) | -39.2% (-57.5% to -18.1%) | significant, better |
| LibriSpeech: ours vs stock small | 2.9% | 4.0% | +1.1 pts (+0.8 pts to +1.5 pts) | +38.7% (+24.6% to +57.3%) | significant, worse |

\* Val was used to pick the best checkpoint (step 800
of 900), so its gain is optimistic. Test was never used for any decision.
A change whose CI includes zero is reported as "not significant".

## 3. Breakdown on Svarah test

There is no speaker id in Svarah, so a "speaker" here is a pseudo-speaker built from the
dataset's demographic fields ([ADR-0002](../docs/adr/0002-speaker-disjoint-split.md)). Svarah
has no read-vs-spontaneous label, so that breakdown is not possible.

**By native language.** Every language has only 1–2 test speakers, so each row is one or two
people, not an accent group. Read these as anecdotes.

| Group | Test speakers | Words | Stock | Ours | Change | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Malayalam | 1 | 2282 | 10.2% | 7.8% | -2.4 pts | < 3 speakers: unreliable |
| Kashmiri | 1 | 2095 | 7.6% | 8.0% | +0.4 pts | < 3 speakers: unreliable |
| Nepali | 1 | 1796 | 15.5% | 27.0% | +11.5 pts | < 3 speakers: unreliable |
| Tamil | 2 | 1094 | 28.6% | 6.4% | -22.2 pts | < 3 speakers: unreliable |
| Gujarati | 1 | 856 | 6.0% | 4.6% | -1.4 pts | < 3 speakers: unreliable |
| Maithili | 1 | 817 | 4.7% | 3.3% | -1.3 pts | < 3 speakers: unreliable |
| Kannada | 2 | 778 | 5.8% | 5.0% | -0.8 pts | < 3 speakers: unreliable |
| Telugu | 2 | 776 | 5.8% | 5.3% | -0.5 pts | < 3 speakers: unreliable |
| Bengali | 1 | 554 | 5.1% | 2.3% | -2.7 pts | < 3 speakers: unreliable |
| Konkani | 1 | 525 | 9.1% | 8.2% | -1.0 pts | < 3 speakers: unreliable |
| Punjabi | 1 | 514 | 7.2% | 9.1% | +1.9 pts | < 3 speakers: unreliable |
| Odia | 1 | 378 | 11.4% | 7.1% | -4.2 pts | < 3 speakers: unreliable |
| Hindi | 1 | 278 | 7.6% | 6.1% | -1.4 pts | < 3 speakers: unreliable |
| Assamese | 1 | 256 | 20.7% | 14.1% | -6.6 pts | < 3 speakers: unreliable |
| Dogri | 1 | 254 | 6.3% | 6.3% | +0.0 pts | < 3 speakers: unreliable |
| Urdu | 1 | 237 | 3.8% | 3.8% | +0.0 pts | < 3 speakers: unreliable |
| Marathi | 1 | 233 | 10.7% | 9.9% | -0.9 pts | < 3 speakers: unreliable |
| Bodo | 1 | 132 | 10.6% | 3.8% | -6.8 pts | < 3 speakers: unreliable |

![Per-language WER](figures/groups_language.png)

**By gender**

| Group | Test speakers | Words | Stock | Ours | Change | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Female | 13 | 10282 | 11.6% | 10.4% | -1.1 pts |  |
| Male | 8 | 3573 | 7.4% | 5.9% | -1.6 pts |  |

**By age group**

| Group | Test speakers | Words | Stock | Ours | Change | Note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 18-30 | 6 | 6582 | 13.7% | 11.9% | -1.8 pts |  |
| 30-45 | 7 | 4048 | 8.0% | 7.5% | -0.4 pts |  |
| 45-60 | 4 | 1908 | 4.8% | 4.0% | -0.8 pts |  |
| 60+ | 4 | 1317 | 10.6% | 8.9% | -1.7 pts |  |

## 4. Error analysis (Svarah test)

| Error type (test) | Stock | Ours |
| --- | ---: | ---: |
| substitutions | 722 | 643 |
| deletions | 244 | 203 |
| insertions | 489 | 436 |
| hallucinated outputs (> 2x reference length or a 4-gram repeated 3+ times) | 7 | 2 |

### Repetition loops dominate the test uncertainty

Greedy decoding has no guard against repetition loops. When a model loops, one short clip can
add 200+ insertions, which is more than 1.5 WER points of a 13,855-word test set.
Both models do it on different clips:

| Clip | Ref words | Stock errors | Ours errors | Flagged in | Reference |
| --- | ---: | ---: | ---: | --- | --- |
| `281474976886810_f1861_chunk_4` | 1 | 225 | 0 | stock | Nila |
| `281474976888866_f2195_chunk_18` | 11 | 0 | 221 | ours | use that two needles to knit and prepare socks, sweater, be… |
| `281474976883948_f1921_chunk_3` | 9 | 12 | 11 | stock+ours | The artistic field of Kerala comprises ancient classical art |
| `281474976887155_f2742_chunk_1` | 1 | 11 | 0 | stock | 85740051518 |
| `281474976894807_f1304_chunk_0` | 1 | 7 | 1 | stock | Visual |
| `281474976886810_f1861_chunk_1` | 1 | 4 | 1 | stock | Sutha |
| `281474976883938_f1692_chunk_1` | 1 | 4 | 1 | stock | Thomas |
| `281474976883938_f1692_chunk_0` | 1 | 3 | 1 | stock | Irevi |

The worst loop for each model costs about the same: 225 errors for stock and 221 for ours, so in the totals they nearly cancel. What they do is make the per-speaker error rates very uneven, which is why the test CI is so wide.

*Post-hoc check, not the headline:* removing the 8 clips flagged in either system
gives stock 8.6% vs ours 7.6%, change -1.0 pts
(95% CI -1.7 pts to -0.4 pts), **significant, better**. This was
decided after seeing the test results, so it is a diagnostic only. The fix that would be
decided in advance is a repetition guard in decoding (e.g. a compression-ratio check with
temperature fallback, as Whisper's own long-form decoder does) applied to every model, then
everything re-run.

### Top 20 word substitutions

Normalized text, so casing and punctuation differences are not counted.

| # | Stock: reference → output | n | Ours: reference → output | n |
| ---: | --- | ---: | --- | ---: |
| 1 | a → the | 6 | the → a | 6 |
| 2 | knit → need | 5 | knit → need | 5 |
| 3 | the → a | 5 | tikka → tika | 5 |
| 4 | pincode → code | 5 | chakrati → sankrati | 4 |
| 5 | people → pupils | 4 | people → pupils | 4 |
| 6 | et → etc | 4 | and → an | 3 |
| 7 | dasai → sai | 3 | maghi → magi | 3 |
| 8 | goan → govan | 3 | they → the | 3 |
| 9 | 2 → too | 3 | 10th → 10 | 3 |
| 10 | dasai → say | 3 | et → etc | 3 |
| 11 | bhailini → bhaileini | 3 | equipments → equipment | 3 |
| 12 | 5 → bye | 3 | bhailini → bhoilini | 3 |
| 13 | flour → floor | 3 | and → in | 3 |
| 14 | starts → stars | 3 | a → the | 3 |
| 15 | yarns → yans | 2 | starts → stars | 3 |
| 16 | jio → geomoney | 2 | nipah → nepa | 2 |
| 17 | cat → catch | 2 | yarns → yans | 2 |
| 18 | maghi → magi | 2 | balanced → balance | 2 |
| 19 | chakrati → shakrati | 2 | pin → pincode | 2 |
| 20 | makhana → makhanas | 2 | makhana → makhanas | 2 |

## 5. Examples

Not hand-picked: 10 clips drawn at random (seed 42), then the 5 clips where ours lost
the most and the 5 where it gained the most, by error count.

| Kind | Errors stock → ours | Reference | Stock | Ours |
| --- | ---: | --- | --- | --- |
| random | 0 → 0 | and the accent has improved a lot | and the accent has improved a lot. | And the accent has improved a lot |
| random | 2 → 2 | Every artist needs goals and aspirations about their future as an artist | Every artist needs goals and aspirations about their future as artists. | Every artist needs goals and aspirations about a future as artist |
| random | 4 → 4 | due to development, the mobile network companies have started to | The mobile companies, the mobile network companies I have started to | Due to development, the mobile companies, the net mobile network companies have started to |
| random | 0 → 3 | grandmother, they were cooking that way and we also cook in the same way | grandmother they were cooking that way and we also cook in the same way. | grandmother they were cooking that way and we also go kind of the same way. |
| random | 3 → 5 | Got Manna Ragi Malt instead of Sri Sri Tattva Vanilla Health Drink. | Got Manna Ragi malt instead of Shri Shri Tattva Venilam Health Drink. | got Manna Ragi malt instead on Shri Shri Tatva Vanillam Health Drink |
| random | 0 → 0 | English language is the upper hand language. Of course in India, not only in India, mostly everywhere in the world. | English language is the upper hand language of course in India not only in India mostly everywhere in the world | English language is the upper hand language of course in India, not only in India, mostly everywhere in the world |
| random | 0 → 0 | Terracotta pottery is widely known | Terracotta pottery is widely known | Terracotta pottery is widely known |
| random | 0 → 0 | a roti for my family. | a roti for my family. | a roti for my family. |
| random | 3 → 3 | And that is on the social media. And they are posting it on social media like YouTube, et cetera. This has led to more vibrant vibrance in the entertainment in… | and that is on the social media and they are posting it on social media like YouTube etc. This has led to more vibrant, vibrant, vibrance in the entertainment … | and that is on the social media and they are posting it on social media like YouTube, etc. This has led to more vibrant in the entertainment industry. |
| random | 1 → 1 | Follow | Hello? | hallow |
| worst | 0 → 221 | use that two needles to knit and prepare socks, sweater, beanie | use that two needles to knit and prepare socks sweater beanie | use that two needles two needles two needles two needles two needles two needles two needles two needles two needles two needles two needles two needles two ne… |
| worst | 2 → 13 | and the younger ones visits each and every home of the relatives and they put tikka on | The younger ones visit each and every home of the relatives and they put tikka on | The younger ones visit every each and every homes of the relatives, each and every home of the relatives and their Puttika on |
| worst | 0 → 7 | or their own state has to offer. | or their own state has to offer. | So |
| worst | 2 → 7 | G.B. Shaw's Pygmalion is a wonderful play. | BGB Shaw's Pygmalion is a wonderful play. | G.B. |
| worst | 0 → 5 | It also helps us to understand each other in a much better way. It teaches us how to adjust | It also helps us to understand each other in a much better way. It teaches us how to adjust | It also helps us to understand each other in a much better way. It helps us, it teaches us how to adjust our emotions. |
| best | 225 → 0 | Nila | the state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the… | Nila |
| best | 14 → 1 | embroidery. And there we use to teach us the basic embroidery patterns like running stage, | embroidery pattern. | embroidery. And there we used to teach us the basic embroidery patterns like running stage |
| best | 11 → 0 | 85740051518 | 8, 5, 7, 4, 0, 0, 5, 1, 5, 1, 8 | 85740051518 |
| best | 10 → 2 | Me and my partner both are lovers of road trips. | Mien mein Patno, puta la voiz obrutschit. | me and my partner both are lovers of Root Trip |
| best | 7 → 0 | Please dont send GoodDiet Cold Pressed Coconut Oil of Fresho Signature brand. | Place Don't Send, Good Diet, Cold Pressed, Coconut Oil or Fresso Signature Brand. | Please dont send GoodDiet Cold Pressed Coconut Oil of Fresho Signature brand. |

## 6. Training

12,976,128 of 254,711,040 parameters trained
(5.09%): LoRA r=32, alpha=64 on
q/k/v/out and fc1/fc2 in every layer. 900 steps (6 epochs) at effective batch 32, learning rate
5e-4 with linear decay; val WER every 100 steps; best = step
800. A 50-step sanity run came first (train loss
0.80 → 0.32, val WER 7.2%).

![Val WER by step](figures/training_val_wer.png)

## 7. Limitations

- **Small test set.** 21 speaker groups, 1.814 h. CIs on
  test are about 8 points wide, so only a large effect could reach significance.
- **Pseudo-speakers.** Svarah has no speaker ids. Speakers were reconstructed from 8
  demographic fields (115 combinations; 111 groups after merging near-duplicates, vs 117
  speakers on the dataset card). Someone whose metadata differs in 2+ fields could appear as
  two groups, possibly in different splits. Unlikely, but not ruled out.
- **Little training data.** 6.874 h from 79 speaker groups.
- **One seed.** Training on a GPU is not bit-for-bit repeatable, and the run-to-run spread
  looks large (see below). A proper claim needs 3+ seeds.
- **Lost first run.** A first run with the same code and config (commit 24f8755, 13 Dec) ran in a Kaggle interactive session that ended before its files were saved. Only its printed summary lines survive: Svarah test WER 7.8% (95% CI 6.0–9.7%), LibriSpeech-500 WER 4.1% (3.4–4.8%). It is not in the tables because its predictions are gone and nothing about it can be checked, but it shows how much two runs of the same config can differ (7.8% vs 9.2% on test).
- **Forgetting.** LoRA made LibriSpeech worse by +1.1 pts, and that rise is
  significant. Mixing some general English into training, a smaller rank, or fewer steps might
  reduce it; not tried.
- **Greedy decoding loops.** See section 4. They add noise to every number here.
- **No read-vs-spontaneous label** in Svarah, so that breakdown is missing.
- **Shopping-mini not recorded**, so there is no in-domain (e-commerce) number.
- **Filtering.** 0 Svarah clips over 30 s and 0 empty
  transcripts were dropped (out of 6656); 3 of the 500 LibriSpeech clips are over
  30 s and were dropped for every model.
