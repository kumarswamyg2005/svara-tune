"""Score the 8-bit browser models against the fp16 GPU results on the same random test clips.

    uv run --with "optimum[onnxruntime]==2.1.0" --with optimum-onnx==0.1.0 \
        python scripts/check_onnx.py --onnx /tmp/onnx --n 100

Writes reports/browser_check.json. Same decoding settings as decode.decode_config().
"""

import argparse
import json
import random

from svara.data import ROOT, decode_rows, load_split_rows
from svara.decode import decode_config
from svara.metrics import compute_wer
from svara.policy import SEED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import WhisperProcessor

    rows = sorted(
        load_split_rows("test", ROOT / "data/splits/svarah_split_v1.json"), key=lambda r: r["id"]
    )
    rows = decode_rows(random.Random(SEED).sample(rows, a.n))
    ids = {r["id"] for r in rows}
    cfg = decode_config()
    out = {
        "n_clips": a.n,
        "seed": SEED,
        "quantization": "dynamic 8-bit (MatMul/Gemm), onnxruntime CPU",
    }
    for kind, run in [
        ("stock", "test__openai-whisper-small"),
        ("ours", "test__openai-whisper-small__runs-lora_small_r32_s42-adapter"),
    ]:
        proc = WhisperProcessor.from_pretrained(f"{a.onnx}/{kind}")
        model = ORTModelForSpeechSeq2Seq.from_pretrained(
            f"{a.onnx}/{kind}",
            subfolder="onnx",
            encoder_file_name="encoder_model_quantized.onnx",
            use_merged=True,
        )
        hyps = []
        for r in rows:
            feats = proc(r["array"], sampling_rate=16_000, return_tensors="pt").input_features
            gen = model.generate(
                input_features=feats,
                language=cfg["language"],
                task=cfg["task"],
                num_beams=1,
                do_sample=False,
                max_new_tokens=cfg["max_new_tokens"],
            )
            hyps.append(proc.batch_decode(gen, skip_special_tokens=True)[0].strip())
        gpu = {
            p["id"]: p["hyp"]
            for p in map(json.loads, open(ROOT / "runs" / run / "predictions.jsonl"))
            if p["id"] in ids
        }
        refs = [r["text"] for r in rows]
        out[f"{kind}_q8"] = compute_wer(refs, hyps)
        out[f"{kind}_fp16"] = compute_wer(refs, [gpu[r["id"]] for r in rows])
        out[f"{kind}_identical_outputs"] = sum(
            h == gpu[r["id"]] for h, r in zip(hyps, rows, strict=True)
        )
        print(kind, {k: v for k, v in out.items() if k.startswith(kind)})
    (ROOT / "reports/browser_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
