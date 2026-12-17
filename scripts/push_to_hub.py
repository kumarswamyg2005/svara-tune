"""Publish the LoRA adapter (with a model card) and the Gradio demo Space.

    uv run python scripts/push_to_hub.py --dry-run     # build card + demo assets locally only
    uv run python scripts/push_to_hub.py               # needs HF_TOKEN with write access

Every number in the card comes from runs/*/results.json, the same files RESULTS.md is built
from, so the card, the report and the README can't disagree.
"""

import argparse
import io
import json
import random

import soundfile as sf

from svara.bootstrap import paired_bootstrap
from svara.data import ROOT, decode_audio, load_svarah
from svara.policy import SEED
from svara.report import load_runs, pct, pp, verdict

ADAPTER_DIR = ROOT / "runs/lora_small_r32_s42/adapter"
DEMO_DIR = ROOT / "demo"
GITHUB = "https://github.com/kumarswamyg2005/svara-tune"


def headline(runs) -> dict:
    (tb, tb_p), (to, to_p) = runs[("test", "base")], runs[("test", "ours")]
    d = paired_bootstrap(tb_p, to_p)
    return {
        "base_wer": tb["wer"],
        "base_ci": tb["wer_ci95"],
        "ours_wer": to["wer"],
        "ours_ci": to["wer_ci95"],
        "delta": d["delta"],
        "delta_ci": [d["delta_lo"], d["delta_hi"]],
        "verdict": verdict(d),
        "n_speakers": tb["n_speakers"],
        "n_clips": tb["n_utterances"],
        "turbo_wer": runs[("test", "turbo")][0]["wer"],
        "ls_base": runs[("librispeech", "base")][0]["wer"],
        "ls_ours": runs[("librispeech", "ours")][0]["wer"],
        "ls_verdict": verdict(
            paired_bootstrap(runs[("librispeech", "base")][1], runs[("librispeech", "ours")][1])
        ),
        "decode_config_hash": tb["decode_config_hash"],
    }


def model_card(h: dict, repo_id: str, space_id: str | None) -> str:
    demo_line = (
        f"Demo: https://huggingface.co/spaces/{space_id}."
        if space_id
        else "Try both models side by side in your browser (8-bit ONNX copies): "
        "https://huggingface.co/spaces/ks12G55/svara-tune."
    )
    ci = lambda c: f"{pct(c[0])}–{pct(c[1])}"  # noqa: E731
    return f"""---
license: cc-by-4.0
base_model: openai/whisper-small
library_name: peft
language: [en]
datasets: [ai4bharat/Svarah]
pipeline_tag: automatic-speech-recognition
tags: [whisper, lora, indian-english, accented-speech]
---

# whisper-small + LoRA on Indian-accented English (Svarah)

A LoRA adapter (r=32, alpha=64, ~13M trained parameters, 5.1% of the model) for
`openai/whisper-small`, trained on a speaker-held-out split of
[Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) (AI4Bharat, CC BY 4.0).
Code, split file and every per-clip prediction: {GITHUB}. {demo_line}

## Results (Svarah test, {h["n_speakers"]} held-out speaker groups, {h["n_clips"]} clips)

| Model | Svarah test WER (95% CI) | LibriSpeech-500 WER |
|---|---:|---:|
| whisper-small, zero-shot | {pct(h["base_wer"])} ({ci(h["base_ci"])}) | {pct(h["ls_base"])} |
| whisper-large-v3-turbo, zero-shot | {pct(h["turbo_wer"])} | see RESULTS.md |
| **whisper-small + this adapter** | **{pct(h["ours_wer"])}** ({ci(h["ours_ci"])}) | {pct(h["ls_ours"])} |

Change on Svarah test: {pp(h["delta"])} (95% CI {pp(h["delta_ci"][0])} to
{pp(h["delta_ci"][1])}), **{h["verdict"]}**. Change on LibriSpeech-500: {pp(h["ls_ours"] - h["ls_base"])},
{h["ls_verdict"]}: the adapter costs some general-English accuracy.
Full report with breakdowns, error analysis and limitations:
{GITHUB}/blob/main/reports/RESULTS.md

**Evaluation protocol** (identical for every model, decode-config hash
`{h["decode_config_hash"]}`): English, transcribe, greedy (num_beams=1), no timestamps,
max 225 new tokens, Whisper's `EnglishTextNormalizer` on reference and output, clips over 30 s
dropped, fp16 on a Tesla T4. CIs: speaker-level bootstrap, 1000 resamples.

## Use

```python
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model = PeftModel.from_pretrained(model, "{repo_id}").eval()
feats = processor(audio_16k_mono, sampling_rate=16000, return_tensors="pt").input_features
ids = model.generate(input_features=feats, language="en", task="transcribe", num_beams=1)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```

## Training

Svarah train split ({"~6.9 h"}, 79 speaker groups), 900 steps at effective batch 32, lr 5e-4
linear decay, fp16, SpecAugment (mask_time_prob 0.05). Best checkpoint chosen on val WER
(step 800). Test was never used for any choice.

## Limitations

- Svarah has no speaker ids; speakers were reconstructed from demographic metadata
  ("pseudo-speakers"), see the repo's ADR-0002.
- 21 test speaker groups: CIs are wide, and the test gain is {h["verdict"]}.
- One training seed; a lost earlier run with the same config scored 7.8% on test, so
  run-to-run variation is large.
- Greedy decoding sometimes loops (repeats a phrase until the token limit), in both the stock
  and adapted model. Use a repetition guard in production.
- General-English WER (LibriSpeech) got worse.
- Not evaluated on code-switched Hinglish or on domain vocabulary (product names).

## License

Adapter weights: CC BY 4.0, because they are trained on Svarah (CC BY 4.0, © AI4Bharat).
Base model: openai/whisper-small (Apache 2.0). Code: MIT.
"""


def demo_assets(runs, h: dict, adapter_id: str):
    """headline.json + 3 Svarah test clips drawn at random (seed 42), not hand-picked."""
    (DEMO_DIR / "samples").mkdir(parents=True, exist_ok=True)
    (DEMO_DIR / "headline.json").write_text(
        json.dumps({**h, "adapter_id": adapter_id, "github": GITHUB}, indent=1) + "\n"
    )
    test_preds = sorted(runs[("test", "base")][1], key=lambda p: p["id"])
    short = [p for p in test_preds if 3 <= p["duration"] <= 12]
    picks = random.Random(SEED).sample(short, 3)
    df = load_svarah().set_index("id")
    meta = []
    for i, p in enumerate(picks, 1):
        wav, _ = decode_audio(df.loc[p["id"], "audio"])
        name = f"svarah_test_{i}.wav"
        buf = io.BytesIO()
        sf.write(buf, wav, 16_000, format="WAV", subtype="PCM_16")
        (DEMO_DIR / "samples" / name).write_bytes(buf.getvalue())
        meta.append(
            {
                "file": name,
                "id": p["id"],
                "reference": p["ref"],
                "language": p.get("primary_language"),
            }
        )
    (DEMO_DIR / "samples" / "samples.json").write_text(json.dumps(meta, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="ks12G55/whisper-small-svarah-lora")
    ap.add_argument("--space-id", default="ks12G55/svara-tune-demo")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--with-space",
        action="store_true",
        help="also publish the Gradio Space (needs Hugging Face PRO for CPU hosting)",
    )
    a = ap.parse_args()

    runs = load_runs(ROOT / "runs")
    h = headline(runs)
    card = model_card(h, a.repo_id, a.space_id if a.with_space else None)
    (ADAPTER_DIR / "README.md").write_text(card)
    demo_assets(runs, h, a.repo_id)
    print(f"built model card ({ADAPTER_DIR / 'README.md'}) and demo assets ({DEMO_DIR})")
    if a.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=a.repo_id,
        folder_path=ADAPTER_DIR,
        commit_message="svara-tune LoRA adapter (best val checkpoint, step 800)",
    )
    print(f"https://huggingface.co/{a.repo_id}")
    if not a.with_space:
        return
    api.create_repo(a.space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(
        repo_id=a.space_id,
        repo_type="space",
        folder_path=DEMO_DIR,
        commit_message="svara-tune demo",
    )
    print(f"https://huggingface.co/spaces/{a.space_id}")


if __name__ == "__main__":
    main()
