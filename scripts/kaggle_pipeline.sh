#!/usr/bin/env bash
# Everything the Kaggle notebook runs, in order. Stops at the first failure.
#   bash scripts/kaggle_pipeline.sh [baselines|sanity|train|finetuned|all]
set -euo pipefail
cd "$(dirname "$0")/.."
# Kaggle gives "T4 x2". Use one card: two would make Trainer double the effective batch (32 -> 64).
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1  # stream logs live instead of in chunks
mkdir -p runs
exec > >(tee -a runs/pipeline.log) 2>&1  # full log is saved with the results
EVAL="uv run python scripts/evaluate.py"
ADAPTER=runs/lora_small_r32_s42/adapter
SETS="val test librispeech"
[ -f data/shopping_mini/manifest.jsonl ] && SETS="$SETS shopping_mini"

baselines() {
  for m in openai/whisper-small openai/whisper-large-v3-turbo; do
    for s in $SETS; do $EVAL --model "$m" --split "$s"; done
  done
}
sanity()    { uv run python scripts/train.py --config configs/lora_small.yaml --sanity; }
train()     { uv run python scripts/train.py --config configs/lora_small.yaml; }
finetuned() { for s in $SETS; do $EVAL --model openai/whisper-small --adapter "$ADAPTER" --split "$s"; done; }

case "${1:-all}" in
  baselines|sanity|train|finetuned) "$1" ;;
  all) baselines; sanity; train; finetuned ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
# keep outputs small: drop intermediate checkpoints (the best one is saved as the adapter)
rm -rf runs/*/checkpoint-*
