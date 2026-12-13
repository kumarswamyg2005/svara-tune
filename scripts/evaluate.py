"""Score a model on one eval set with the fixed protocol (ADR-0003).

uv run python scripts/evaluate.py --model openai/whisper-small --split test
uv run python scripts/evaluate.py --model openai/whisper-small \
        --adapter runs/lora_small/adapter --split test
"""

import argparse
import logging

from svara.evaluate import EVAL_SETS, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", help="local adapter dir or Hub id")
    p.add_argument("--split", required=True, choices=EVAL_SETS)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--limit", type=int, help="smoke tests only; report.py ignores limited runs")
    p.add_argument("--manifest", help="override the shopping_mini manifest (tests)")
    p.add_argument("--out", default=None, help="output root (default runs/)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    kw = {"out_root": a.out} if a.out else {}
    r = evaluate(a.model, a.adapter, a.split, a.batch_size, a.device, a.limit, a.manifest, **kw)
    lo, hi = r["wer_ci95"]
    print(
        f"{r['run_id']}: WER {r['wer']:.1%} (95% CI {lo:.1%}-{hi:.1%}), "
        f"raw {r['raw_wer']:.1%}, n={r['n_utterances']} utts / {r['n_speakers']} speakers"
    )


if __name__ == "__main__":
    main()
