# ADR-0001: LoRA on whisper-small

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Kumaraswamy

## Context

The goal is to show that adapting Whisper to Indian-accented English lowers WER, measured
honestly. Constraints: free compute (one 16 GB T4, Kaggle sessions capped at ~9-12 h), about
three days of training budget, ~6.7 h of usable training audio after the 70% speaker split.
The adapter should be small enough to publish and load in a free Hugging Face Space.

## Decision

Fine-tune `openai/whisper-small` (242M params) with LoRA (r=32, alpha=64, dropout 0.05) on
q/k/v/out projections and fc1/fc2 in every encoder and decoder layer. Report
`openai/whisper-large-v3-turbo` zero-shot as a reference ceiling, not as a training target.

## Options Considered

### Option A: LoRA on whisper-small (chosen)
| Dimension | Assessment |
|---|---|
| Complexity | Low: `peft` wraps the model; Seq2SeqTrainer unchanged |
| Cost | Fits a T4 in fp16 with gradient checkpointing; ~1-2 h per epoch-set |
| Artifact | ~50 MB adapter |
| Familiarity | Standard recipe; reviewers know it |

**Pros:** cheap, fast iteration, small artifact, frozen base limits forgetting of general English.
**Cons:** lower ceiling than full fine-tuning; rank is one more hyperparameter.

Trainable parameters, worked out by hand: each adapted linear layer adds r x (in + out). With
d_model 768 and FFN 3072, that is 49,152 per attention projection and 122,880 per FFN layer.
Encoder layers have 4 attention projections, decoder layers 8 (self + cross), all have 2 FFN
layers: 12 x 442,368 + 12 x 638,976 = ~13.0M trainable, about 5% of the model. (The often-quoted
1-2% applies to attention-only adapters at lower rank.) train.py prints the exact count.

### Option B: Full fine-tune of whisper-small
| Dimension | Assessment |
|---|---|
| Complexity | Low code, higher risk of overfitting ~7 h of audio from ~80 speakers |
| Cost | Fits a T4 with 8-bit Adam or small batches; slower |
| Artifact | ~970 MB |

**Pros:** highest ceiling for this model size.
**Cons:** more forgetting risk, larger artifact, harder to host. Kept as a stretch ablation.

### Option C: LoRA on a larger model (medium / large-v3-turbo)
| Dimension | Assessment |
|---|---|
| Complexity | Same code |
| Cost | Large models are slow on a T4; fewer experiments fit in the week |
| Demo | CPU Space inference too slow |

**Pros:** lower absolute WER.
**Cons:** the interesting number is the *change* from adaptation, and a small model shows it
with more room to improve and faster turnaround. Large-v3-turbo zero-shot is still reported so
readers can see where ours sits against a bigger stock model.

## Trade-off Analysis

We trade absolute WER for speed, cost and a clean before/after comparison. If ours does not beat
large-v3-turbo zero-shot, that is reported, not hidden: the claim is "adaptation helps a small
model", not "we beat Whisper".

## Consequences

- Easier: many runs per day, adapter on the Hub, a CPU demo.
- Harder: the headline absolute WER will be worse than the largest models.
- Revisit: full fine-tune ablation and a second seed if time remains.

## Action Items
1. [ ] configs/lora_small.yaml with the values above.
2. [ ] train.py prints trainable parameter count and percent.
3. [ ] Stretch: full fine-tune row in RESULTS.md.
