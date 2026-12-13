"""Fine-tune Whisper with LoRA on the Svarah train split.

uv run python scripts/train.py --config configs/lora_small.yaml
uv run python scripts/train.py --config configs/lora_small.yaml --sanity   # 50 steps
"""

import argparse
import logging
import sys

from svara.data import ROOT
from svara.train import TrainConfig, check_sanity, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--sanity", action="store_true", help="50 steps, val every 25, own run dir")
    p.add_argument("--model-id", help="override (e.g. openai/whisper-tiny for a CPU dry run)")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--eval-steps", type=int)
    p.add_argument("--batch-size", type=int, dest="per_device_batch_size")
    p.add_argument("--grad-accum", type=int, dest="grad_accum_steps")
    p.add_argument("--max-train-samples", type=int)
    p.add_argument("--max-val-samples", type=int)
    p.add_argument("--run-id")
    a = vars(p.parse_args())
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config, sanity = a.pop("config"), a.pop("sanity")
    if sanity:
        a = {
            "max_steps": 50,
            "eval_steps": 25,
            "warmup_steps": 10,
            **{k: v for k, v in a.items() if v},
        }
        a.setdefault("run_id", "sanity_50")
    cfg = TrainConfig.from_yaml(config, **a)
    train(cfg)
    if sanity:
        stock = ROOT / "runs/val__openai-whisper-small/results.json"
        problems = check_sanity(ROOT / "runs" / cfg.run_id, stock)
        if problems:
            sys.exit("SANITY FAILED, do not start the full run:\n  " + "\n  ".join(problems))
        print("sanity passed")


if __name__ == "__main__":
    main()
