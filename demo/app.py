"""svara-tune demo: stock whisper-small vs whisper-small + LoRA, side by side.

One copy of whisper-small is loaded; the adapter is switched off for the stock transcript
(peft's disable_adapter), so both columns use the same weights, decoding and audio.
"""

import difflib
import html
import json
import os
from pathlib import Path

import gradio as gr
import librosa
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

HERE = Path(__file__).parent
H = json.loads((HERE / "headline.json").read_text())
SAMPLES = json.loads((HERE / "samples" / "samples.json").read_text())
BASE = "openai/whisper-small"

processor = WhisperProcessor.from_pretrained(BASE)
model = PeftModel.from_pretrained(
    WhisperForConditionalGeneration.from_pretrained(BASE),
    os.environ.get("ADAPTER_ID", H["adapter_id"]),
).eval()


@torch.inference_mode()
def _decode(audio):
    feats = processor(audio, sampling_rate=16_000, return_tensors="pt").input_features
    # same settings as the evaluation (greedy, English, no timestamps, 225 new tokens)
    ids = model.generate(
        input_features=feats,
        language="en",
        task="transcribe",
        num_beams=1,
        do_sample=False,
        return_timestamps=False,
        max_new_tokens=225,
    )
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _marked(words, other):
    """Underline the words of `words` that are not matched in `other`."""
    sm = difflib.SequenceMatcher(
        a=[w.lower().strip(".,?!") for w in words],
        b=[w.lower().strip(".,?!") for w in other],
        autojunk=False,
    )
    out = []
    for op, i1, i2, _, _ in sm.get_opcodes():
        chunk = html.escape(" ".join(words[i1:i2]))
        if chunk:
            out.append(chunk if op == "equal" else f"<u>{chunk}</u>")
    return " ".join(out) or "<span class='muted'>(empty)</span>"


def transcribe(path):
    if not path:
        return "", "", ""
    audio, _ = librosa.load(path, sr=16_000, mono=True)
    if len(audio) > 30 * 16_000:
        audio = audio[: 30 * 16_000]
    with model.disable_adapter():
        stock = _decode(audio)
    ours = _decode(audio)
    s, o = stock.split(), ours.split()
    ref = next((x["reference"] for x in SAMPLES if Path(path).name == x["file"]), None)
    ref_html = f"<div class='ref'>Reference: {html.escape(ref)}</div>" if ref else ""
    return (
        f"<div class='tx'>{_marked(s, o)}</div>",
        f"<div class='tx'>{_marked(o, s)}</div>",
        ref_html,
    )


def pick(name):
    return str(HERE / "samples" / name) if name else None


p = lambda x: f"{100 * x:.1f}%"  # noqa: E731
lo, hi = H["delta_ci"]
HEADER = f"""
<div class="hdr">
  <div class="title">svara-tune <span class="muted">·</span> Whisper-small + LoRA on
  Indian-accented English</div>
  <div class="num">WER on Svarah test: {p(H["base_wer"])} → {p(H["ours_wer"])}
  <span class="muted">({100 * H["delta"]:+.1f} pts, 95% CI {100 * lo:+.1f} to {100 * hi:+.1f};
  {H["verdict"]}; {H["n_speakers"]} held-out speaker groups)</span></div>
  <div class="links"><a href="{H["github"]}">repo</a>
  <a href="https://huggingface.co/{H["adapter_id"]}">model card</a>
  <a href="{H["github"]}/blob/main/reports/RESULTS.md">full results</a></div>
</div>"""
NOTE = f"""<div class="note">Trained on ~6.9 h of Svarah (AI4Bharat, CC BY 4.0) read and
spontaneous Indian-accented English; the sample clips are Svarah test clips drawn at random.
It is not better on general English (LibriSpeech WER {p(H["ls_base"])} → {p(H["ls_ours"])}),
has not seen Hinglish or product names, and, like stock Whisper, can loop on short clips.
Underlined words differ between the two transcripts.</div>"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=JetBrains+Mono&display=swap');
.gradio-container {background:#0F1115 !important; color:#E6E6E6; font-family:Inter, sans-serif;
  max-width: 980px !important;}
.hdr {border-bottom:1px solid #2A2E36; padding:8px 0 14px;}
.title {font-size:20px; font-weight:600;}
.num {font-family:'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; margin-top:6px;}
.muted {color:#8A8F98;}
.links a {color:#2F9E8F; margin-right:16px; text-decoration:none;}
.links {margin-top:6px;}
.col-label {font-size:13px; color:#8A8F98; margin-bottom:4px;}
.col-label.ours {color:#2F9E8F;}
.tx {font-family:'JetBrains Mono', monospace; font-size:15px; line-height:1.6; min-height:90px;
  border:1px solid #2A2E36; border-radius:4px; padding:12px;}
.tx u {text-decoration-color:#C8553D; text-decoration-thickness:2px; text-underline-offset:3px;}
.ref {font-family:'JetBrains Mono', monospace; color:#8A8F98; font-size:13px;}
.note {color:#8A8F98; font-size:13px; line-height:1.5; border-top:1px solid #2A2E36;
  padding-top:12px;}
* {box-shadow:none !important;}
.gradio-container {margin:0 auto !important;}
footer {display:none !important;}
"""
THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(*(["#2F9E8F"] * 11)),
    neutral_hue="gray",
    radius_size="sm",
    font=["Inter", "sans-serif"],
    font_mono=["JetBrains Mono", "monospace"],
).set(
    body_background_fill="#0F1115",
    body_text_color="#E6E6E6",
    block_background_fill="#0F1115",
    block_border_color="#2A2E36",
    button_primary_background_fill="#2F9E8F",
    button_primary_text_color="#0F1115",
)

with gr.Blocks(title="svara-tune") as demo:
    gr.HTML(HEADER)
    with gr.Row():
        audio = gr.Audio(
            sources=["microphone", "upload"], type="filepath", label="Record or upload"
        )
        sample = gr.Dropdown(
            [s["file"] for s in SAMPLES], label="or pick a Svarah test clip", value=None
        )
    run = gr.Button("Transcribe", variant="primary")
    ref = gr.HTML()
    with gr.Row():
        with gr.Column():
            gr.HTML("<div class='col-label'>Stock whisper-small</div>")
            stock = gr.HTML("<div class='tx'></div>")
        with gr.Column():
            gr.HTML("<div class='col-label ours'>Fine-tuned (ours)</div>")
            ours = gr.HTML("<div class='tx'></div>")
    gr.HTML(NOTE)
    sample.change(pick, sample, audio)
    run.click(transcribe, audio, [stock, ours, ref])

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
