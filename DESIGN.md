# DESIGN.md — svara-tune

Vernacular: a lab bench. An oscilloscope trace, a measurement logbook. The reader is an ML engineer checking whether the numbers are honest. Every visual choice should make comparison easier, not prettier.

## Tokens
- Background: #0F1115 (demo) / #FFFFFF (charts in README)
- Ink: #E6E6E6 on dark, #1A1A1A on light
- Muted: #8A8F98
- Baseline colour: #8A8F98 (grey — it is the reference)
- Ours colour: #2F9E8F (one accent, one job: marks the fine-tuned model everywhere)
- Regression colour: #C8553D (only when ours is worse — never decorative)
- Radius: 4px max. No shadows.

## Type
- Inter for UI text, JetBrains Mono for transcripts and numbers. Nothing else.
- Numbers right-aligned, tabular figures, WER always to 1 decimal with "%".

## Website (site/index.html), revised 2026-12-17

The first version (dark #0F1115, Inter + JetBrains Mono, teal accent, five identical step
cards) read as AI-generated. It now follows the `human-web-design` skill:
- Genre: a short lab report with one working instrument in it. Readers are ML engineers.
- Type: IBM Plex Sans (built for technical documentation, has tabular figures); IBM Plex Mono
  only for raw model output.
- Color: white page, ink #1A1A1A, links #1A4FA0 underlined. Teal = ours, grey = stock, red =
  regression, same as the charts. Differing words get a pale yellow marker, like tracked changes.
- Layout: 680px reading column, tables and figures up to 880px. Only the test bench is boxed,
  because it is the one thing the reader operates. Pipeline is a table, not cards.
- Voice: first person, numbers first, byline and date at the top.

## Demo layout (Gradio, local only)
```
+--------------------------------------------------------------+
| svara-tune  ·  Whisper-small + LoRA on Indian-accented English|
| WER on Svarah test: 00.0% → 00.0%  (95% CI ...)   [repo] [card]|
+--------------------------------------------------------------+
| [ Record ]  [ Upload .wav ]    or pick a sample:  [ v ]       |
+------------------------------+-------------------------------+
| Stock whisper-small          | Fine-tuned (ours)             |
| mono transcript              | mono transcript               |
| words that differ underlined | words that differ underlined  |
+------------------------------+-------------------------------+
| 3-line note: what data, what it is not good at yet            |
+--------------------------------------------------------------+
```

## Charts
- Paired dot plot per accent group: grey dot (baseline) → teal dot (ours), connected by a thin line. Group label + n speakers on the left.
- CI plot: horizontal intervals, zero line marked.
- Training curve: val WER per step, best checkpoint marked with a small vertical tick.
- Every chart has a title that states the finding in plain words, axis labels with units, and the n.

## Copy
- Plain, factual. "WER dropped from X% to Y% on 23 held-out speakers." Not "massive improvement".
- Say what it is bad at.

## Forbidden
Gradient hero, emoji, uniform rounded cards with identical shadows, all-caps eyebrow labels, arrows appended to button text, default Gradio theme left unstyled, any chart without CI or n.
