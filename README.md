# svara-tune

**Try it in your browser:** [huggingface.co/spaces/ks12G55/svara-tune](https://huggingface.co/spaces/ks12G55/svara-tune).
Record or upload speech and see stock whisper-small and the fine-tuned model side by side.

I fine-tuned whisper-small with LoRA on Svarah, AI4Bharat's 9.6-hour set of Indian-accented
English, and scored it on speakers it never saw in training. The gain is smaller than I hoped.
On 21 held-out speaker groups, WER went from 10.5% to 9.3%; the 95% CI of that change runs
from -6.7 to +2.7 points, so it is not significant. On the validation speakers, which chose the
checkpoint, WER fell from 10.0% to 6.1%. General English got worse: LibriSpeech WER rose from
2.9% to 4.0%, and that rise is significant. Stock whisper-large-v3-turbo gets 7.2% on the same
test set with no training at all. The test CI is wide partly because there are only 21 test
speaker groups, and partly because greedy decoding sometimes loops on a short clip and adds
200-odd errors in one go. One more caveat: Svarah has no speaker ids, so "speakers" here are
rebuilt from demographic metadata. The full report, including every clip where ours got worse,
is in [reports/RESULTS.md](reports/RESULTS.md).

- Adapter and model card: https://huggingface.co/ks12G55/whisper-small-svarah-lora

## Results

Svarah test: 21 held-out speaker groups, 1,227 clips, 1.8 h. Same decoding for every model
(English, greedy, no timestamps, max 225 new tokens), same Whisper `EnglishTextNormalizer`,
Tesla T4 in fp16. CIs are 95%, from a speaker-level bootstrap with 1,000 resamples.

| Model | Svarah test WER (95% CI) | LibriSpeech-500 WER | Params trained |
|---|---:|---:|---:|
| whisper-small, zero-shot | 10.5% (7.1–15.1%) | 2.9% | 0 |
| whisper-large-v3-turbo, zero-shot | 7.2% (5.8–9.0%) | 1.8% | 0 |
| **whisper-small + LoRA (ours)** | **9.3%** (5.7–14.0%) | 4.0% | 13.0M (5.1%) |

| Change, ours minus reference | Points (95% CI) | Verdict |
|---|---:|---|
| Svarah test vs whisper-small | -1.2 (-6.7 to +2.7) | not significant |
| Svarah test vs large-v3-turbo | +2.0 (-1.0 to +5.3) | not significant |
| Svarah val vs whisper-small (picked the checkpoint) | -3.9 (-8.5 to -1.4) | significant, better |
| LibriSpeech-500 vs whisper-small | +1.1 (+0.8 to +1.5) | significant, worse |

![WER change with 95% CIs](reports/figures/ci_wer_change.png)

Per-language breakdown, error analysis, the repetition loops, 20 unpicked example clips and the
training curve: [reports/RESULTS.md](reports/RESULTS.md).

## Reproduce in 3 commands

You need: Python 3.11 via [uv](https://docs.astral.sh/uv/), a Hugging Face token in `HF_TOKEN`
for an account that accepted the [Svarah terms](https://huggingface.co/datasets/ai4bharat/Svarah),
and a CUDA GPU for step 2 (about 2.5 h on one T4).

```bash
uv sync
bash scripts/kaggle_pipeline.sh all     # baselines, 50-step sanity gate, training, evaluation
uv run python scripts/report.py         # rebuilds reports/RESULTS.md and the charts
```

On Kaggle, [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb) clones the repo and runs
step 2. Run it with *Save & Run All (Commit)*; an interactive session loses its files when it ends.

Training on a GPU is not bit-for-bit repeatable, so a rerun will land near, not exactly on,
these numbers. Step 3 alone reproduces the report exactly from the committed
`runs/*/results.json` and `predictions.jsonl`.

## Other commands

```bash
uv run pytest -m "not slow"                       # 41 unit tests, ~10 s, no network
uv run pytest                                     # + end-to-end smoke test (whisper-tiny, CPU)
uv run python scripts/make_split.py               # rebuild the split (already committed)
uv run python scripts/evaluate.py --model openai/whisper-small --split test
uv run python scripts/evaluate.py --model openai/whisper-small \
    --adapter ks12G55/whisper-small-svarah-lora --split test
uv run python scripts/train.py --config configs/lora_small.yaml --sanity
uv run python scripts/push_to_hub.py --dry-run    # builds model card + demo assets only
```

## Demo

**In the browser:** https://huggingface.co/spaces/ks12G55/svara-tune (a static page, no server).
It runs both models with transformers.js on your CPU: record yourself, upload audio, or pick a
test clip. As soon as the page opens it streams two 8-bit ONNX models (about 750 MB) into the
browser's cache, once. On each run it loads one model at a time and frees it afterwards, because
both together need about 3 GB and made an 8 GB laptop swap. On a laptop CPU each model takes
roughly 10-15 s per clip plus a few seconds to load. The 8-bit copies were scored against the
report's GPU outputs on 100 test clips
([reports/browser_check.json](reports/browser_check.json)): ours is unchanged at 8.7%, stock
goes from 8.8% to 9.4%, so in the browser the gap looks slightly larger than it really is. To rebuild:

```bash
uv run --with "optimum[onnxruntime]==2.1.0" --with optimum-onnx==0.1.0 \
    python scripts/export_onnx.py --out /tmp/onnx --push   # merge LoRA, export, quantize, upload
uv run --with "optimum[onnxruntime]==2.1.0" --with optimum-onnx==0.1.0 \
    python scripts/check_onnx.py --onnx /tmp/onnx           # 8-bit vs GPU WER on 100 clips
uv run python scripts/build_site.py --publish               # site/ -> static Space
```

**Locally, full precision:** a Gradio app that transcribes your recording, an upload, or one of three random Svarah test
clips with both models, and underlines the words where they differ. It loads the adapter from
the Hub; on a laptop CPU each clip takes about 15 s.

```bash
uv run --with gradio==6.17.3 python demo/app.py      # then open http://127.0.0.1:7860
```

It is not hosted: Hugging Face now needs a paid plan to run Gradio Spaces on CPU.
`demo/` is ready to publish as a Space (`scripts/push_to_hub.py --with-space`) if that changes.

## Use the adapter

```python
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model = PeftModel.from_pretrained(model, "ks12G55/whisper-small-svarah-lora").eval()
feats = processor(audio_16k_mono, sampling_rate=16000, return_tensors="pt").input_features
ids = model.generate(input_features=feats, language="en", task="transcribe", num_beams=1)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```

## How the comparison is kept fair

The nine rules are listed at the top of [src/svara/policy.py](src/svara/policy.py), with where
each is enforced. In short:

- **No speaker in two splits.** The split is by speaker group (79 / 11 / 21 for
  train / val / test), committed in `data/splits/svarah_split_v1.json`, and checked every time
  it is loaded. Svarah has no speaker ids; [ADR-0002](docs/adr/0002-speaker-disjoint-split.md)
  explains how groups were rebuilt from metadata and what could still leak.
- **Test is never used for a decision.** Training only loads train and val; the checkpoint is
  chosen on val WER.
- **One decoding function, one normalizer, one WER function** for every model. The decode
  config's hash is stored in each result, and the report refuses to mix hashes.
- **Every number is traceable.** Each `results.json` records model, adapter hash, dataset
  revision, split-file hash, library versions and git commit, next to per-clip predictions.
- **Nothing dropped or hand-picked.** Every full run is in the report; example clips are a
  seeded random sample plus the 5 worst and 5 best.

Design notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/adr/](docs/adr/).

## Limitations

- 21 test speaker groups and 1.8 h of test audio. Only a large effect could be significant.
- Speakers are pseudo-speakers rebuilt from 8 demographic fields (111 groups vs 117 speakers on
  the dataset card). A person whose metadata differs in 2+ fields could sit in two splits.
- 6.9 h of training audio from 79 speaker groups, one training seed. An earlier run with the
  same config scored 7.8% on test before its files were lost, so run-to-run spread is large.
- The adapter costs general-English accuracy (LibriSpeech +1.1 points). Not addressed.
- Greedy decoding has no repetition guard, so both models occasionally loop.
- No in-domain shopping test set yet, no Hinglish, and no read-vs-spontaneous breakdown (Svarah
  has no such label).

## Layout

```
configs/          training config (lora_small.yaml)
data/splits/      committed speaker split and LibriSpeech-500 id list
src/svara/        policy, data, split, normalize, metrics, decode, train, evaluate,
                  bootstrap, errors, report
scripts/          thin CLIs, plus kaggle_pipeline.sh
runs/             results.json + predictions.jsonl per eval, training logs (no weights)
reports/          RESULTS.md and figures
demo/             Gradio app (local, full precision)
site/             static browser demo + results page (Hugging Face Space)
docs/             ARCHITECTURE.md and ADRs
tests/            pytest suite
```

## Licenses and data

- Code: MIT ([LICENSE](LICENSE)).
- [Svarah](https://huggingface.co/datasets/ai4bharat/Svarah): CC BY 4.0, © AI4Bharat. Javed et
  al., *Svarah: Evaluating English ASR Systems on Indian Accents*, Interspeech 2023. The three
  clips in `demo/samples/` are from its test split.
- [LibriSpeech](https://www.openslr.org/12): CC BY 4.0. Only 500 ids are committed, no audio.
- Base model `openai/whisper-small`: Apache 2.0. Adapter weights: CC BY 4.0, since they are
  trained on Svarah.
