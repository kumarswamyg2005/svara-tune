"""Export stock whisper-small and whisper-small+LoRA (merged) to ONNX for the browser demo.

Both go through the identical pipeline (optimum export, then 8-bit dynamic quantization of
MatMul/Gemm weights), so the browser comparison stays like-for-like. Output layout is what
transformers.js expects: configs and tokenizer at the root, model files in onnx/.

    uv run --with "optimum[onnxruntime]==2.1.0" --with optimum-onnx==0.1.0 \
        python scripts/export_onnx.py --out /tmp/onnx [--push] [--skip-export]
"""

import argparse
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[1] / "runs/lora_small_r32_s42/adapter"
BASE = "openai/whisper-small"
GITHUB = "https://github.com/kumarswamyg2005/svara-tune"
REPOS = {
    "stock": "ks12G55/whisper-small-svara-stock-onnx",
    "ours": "ks12G55/whisper-small-svarah-lora-onnx",
}
CARD = """---
library_name: transformers.js
base_model: openai/whisper-small
pipeline_tag: automatic-speech-recognition
license: {license}
---

# {title}

{what} Exported with optimum to ONNX, then 8-bit dynamic quantization of MatMul/Gemm
weights (onnxruntime `quantize_dynamic`, QUInt8). Only the `*_quantized.onnx` files are
shipped; load them in transformers.js with `dtype: 'q8'`.

Used by the in-browser comparison page of svara-tune: {github}
"""


def merged_model(work: Path) -> Path:
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out = work / "merged_src"
    model = PeftModel.from_pretrained(
        WhisperForConditionalGeneration.from_pretrained(BASE), ADAPTER
    )
    model = model.merge_and_unload()  # fold LoRA into the base weights: plain whisper-small shape
    model.save_pretrained(out)
    WhisperProcessor.from_pretrained(BASE).save_pretrained(out)
    model.generation_config.save_pretrained(out)
    return out


def export(src: str, dest: Path):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from optimum.exporters.onnx import main_export

    onnx_dir = dest / "onnx"
    main_export(src, output=onnx_dir, task="automatic-speech-recognition-with-past")
    for f in onnx_dir.iterdir():  # transformers.js wants configs/tokenizer at the root
        if f.suffix != ".onnx" and not f.name.endswith(".onnx_data"):
            f.rename(dest / f.name)
    for name in ("encoder_model", "decoder_model_merged"):
        quantize_dynamic(
            onnx_dir / f"{name}.onnx",
            onnx_dir / f"{name}_quantized.onnx",
            op_types_to_quantize=["MatMul", "Gemm"],  # no Conv: ConvInteger fails in browsers
            weight_type=QuantType.QUInt8,
            extra_options={"EnableSubgraph": True},  # merged decoder keeps weights in If-branches
        )
    for f in onnx_dir.glob("*.onnx*"):  # ship only what the page loads
        if f.stem not in ("encoder_model_quantized", "decoder_model_merged_quantized"):
            f.unlink()


def push(out: Path):
    from huggingface_hub import HfApi

    api = HfApi()
    for kind, repo in REPOS.items():
        card = CARD.format(
            license="apache-2.0" if kind == "stock" else "mit",
            title=repo.split("/")[1],
            what="Unmodified openai/whisper-small."
            if kind == "stock"
            else "openai/whisper-small with the svara-tune LoRA adapter "
            "(ks12G55/whisper-small-svarah-lora) merged into the weights.",
            github=GITHUB,
        )
        (out / kind / "README.md").write_text(card)
        api.create_repo(repo, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=out / kind, commit_message="q8 ONNX export")
        print(f"https://huggingface.co/{repo}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", action="store_true", help="upload both folders to the Hub")
    ap.add_argument("--skip-export", action="store_true", help="reuse an earlier export in --out")
    a = ap.parse_args()
    out = Path(a.out)
    if not a.skip_export:
        export(BASE, out / "stock")
        export(str(merged_model(out)), out / "ours")
    for d in ("stock", "ours"):
        print(
            d,
            sorted(p.relative_to(out / d).as_posix() for p in (out / d).rglob("*") if p.is_file()),
        )
    if a.push:
        push(out)


if __name__ == "__main__":
    main()
