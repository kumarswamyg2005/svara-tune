"""Build site/ (the in-browser demo + explainer) and optionally publish it as a static Space.

    uv run python scripts/build_site.py              # writes site/data.json, copies assets
    uv run python scripts/build_site.py --publish    # + uploads site/ to a static HF Space

Every number on the page comes from site/data.json, which is built from the same committed
results as reports/RESULTS.md.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from push_to_hub import GITHUB, headline  # noqa: E402

from svara.bootstrap import paired_bootstrap  # noqa: E402
from svara.data import ROOT  # noqa: E402
from svara.report import load_runs, verdict  # noqa: E402

SITE = ROOT / "site"
ADAPTER_ID = "ks12G55/whisper-small-svarah-lora"
ONNX = {
    "stock": "ks12G55/whisper-small-svara-stock-onnx",
    "ours": "ks12G55/whisper-small-svarah-lora-onnx",
}
SPACE_ID = "ks12G55/svara-tune"


def onnx_sizes() -> dict:
    """Byte size of each .onnx file, so the page can show one progress bar with a fixed total."""
    from huggingface_hub import HfApi

    api = HfApi()
    return {
        repo: {
            f.rfilename: f.size
            for f in api.model_info(repo, files_metadata=True).siblings
            if f.rfilename.endswith(".onnx")
        }
        for repo in ONNX.values()
    }


def build() -> dict:
    runs = load_runs(ROOT / "runs")
    summary = json.loads((ROOT / "runs/lora_small_r32_s42/train_summary.json").read_text())
    split = json.loads((ROOT / "data/splits/svarah_split_v1.json").read_text())["splits"]
    t = summary["trainable_params"]
    models = []
    for kind, name, params in [
        ("base", "whisper-small, zero-shot", "0"),
        ("turbo", "whisper-large-v3-turbo, zero-shot", "0"),
        (
            "ours",
            "whisper-small + LoRA (ours)",
            f"{t / 1e6:.1f}M ({100 * t / summary['total_params']:.1f}%)",
        ),
    ]:
        r = runs[("test", kind)][0]
        models.append(
            {
                "name": name,
                "ours": kind == "ours",
                "test": r["wer"],
                "test_ci": r["wer_ci95"],
                "ls": runs[("librispeech", kind)][0]["wer"],
                "params": params,
            }
        )
    comps = []
    for split_name, ref, label in [
        ("test", "base", "Svarah test vs stock whisper-small"),
        ("test", "turbo", "Svarah test vs large-v3-turbo"),
        ("val", "base", "Svarah val vs stock small (picked the checkpoint)"),
        ("librispeech", "base", "LibriSpeech-500 vs stock small"),
    ]:
        d = paired_bootstrap(runs[(split_name, ref)][1], runs[(split_name, "ours")][1])
        comps.append(
            {
                "label": label,
                "base": d["base_wer"],
                "ours": d["ours_wer"],
                "delta": d["delta"],
                "lo": d["delta_lo"],
                "hi": d["delta_hi"],
                "verdict": verdict(d),
            }
        )
    check = ROOT / "reports/browser_check.json"
    data = {
        "headline": headline(runs),
        "models": models,
        "comparisons": comps,
        "split": " / ".join(str(split[s]["n_speakers"]) for s in ("train", "val", "test")),
        "github": GITHUB,
        "adapter_id": ADAPTER_ID,
        "onnx": ONNX,
        "onnx_sizes": onnx_sizes(),
        "browser_check": json.loads(check.read_text()) if check.exists() else None,
    }
    SITE.mkdir(exist_ok=True)
    (SITE / "data.json").write_text(json.dumps(data, indent=1) + "\n")
    shutil.copytree(ROOT / "reports/figures", SITE / "figures", dirs_exist_ok=True)
    shutil.copytree(ROOT / "demo/samples", SITE / "samples", dirs_exist_ok=True)
    (SITE / "README.md").write_text(
        "---\ntitle: svara-tune\ncolorFrom: gray\ncolorTo: green\nsdk: static\npinned: false\n"
        "license: mit\nshort_description: Stock vs LoRA whisper-small, in-browser\n"
        f"---\n\nRuns both models in the browser with transformers.js. Code: {GITHUB}\n"
    )
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    build()
    print(f"built {SITE}")
    if a.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(SPACE_ID, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(
            repo_id=SPACE_ID, repo_type="space", folder_path=SITE, commit_message="svara-tune site"
        )
        print(f"https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()
