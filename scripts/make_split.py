"""Inspect Svarah, build the pseudo-speaker split, and fix the LibriSpeech-500 id list.

    uv run python scripts/make_split.py
Writes data/splits/svarah_split_v1.json and data/splits/librispeech500_ids.json.
"""

import json
import logging
import random

import pandas as pd

from svara.data import (
    LIBRISPEECH_FILE,
    LIBRISPEECH_REPO,
    LIBRISPEECH_REVISION,
    META_FIELDS,
    ROOT,
    SVARAH_REPO,
    SVARAH_REVISION,
    _download,
    filter_clips,
    load_svarah,
)
from svara.policy import SEED
from svara.split import make_split, merge_near_duplicates

OUT = ROOT / "data/splits"


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = load_svarah(with_audio=False)
    print("columns:", list(df.columns))
    print(df.drop(columns=["audio", "metakey"]).head(3).to_string(), "\n")
    print(f"rows={len(df)}  hours={df.duration.sum() / 3600:.2f}")
    if "speaker" not in df.columns and "speaker_id" not in df.columns:
        print("NOTE: no speaker id column; using the merged-metadata pseudo-speaker key (ADR-0002)")

    rows, counts = filter_clips(df.to_dict("records"))
    df = pd.DataFrame(rows)
    tuples = [tuple(t) for t in df[META_FIELDS].astype(str).drop_duplicates().values]
    spk_of_tuple = merge_near_duplicates(tuples, gender_index=META_FIELDS.index("gender"))
    df["speaker"] = df["metakey"].map({"|".join(t): s for t, s in spk_of_tuple.items()})
    print(f"metadata combinations={len(tuples)}  pseudo-speakers={df.speaker.nunique()}")

    lang = df.groupby("speaker")["primary_language"].agg(lambda s: sorted(set(s))[0])
    split = make_split(lang.to_dict(), seed=SEED)
    speakers = {
        spk: {
            "language": lang[spk],
            "gender": "/".join(sorted(set(g["gender"]))),
            "members": sorted(set(g["metakey"])),
        }
        for spk, g in df.groupby("speaker")
    }
    data = {
        "version": 1,
        "dataset": SVARAH_REPO,
        "revision": SVARAH_REVISION,
        "seed": SEED,
        "speaker_key": "8 demographic fields; combinations differing in one non-gender field "
        "merged (ADR-0002). Svarah has no speaker id column.",
        "filter": counts,
        "splits": {
            name: {
                "speakers": ids,
                "n_speakers": len(ids),
                "utterances": int(df.speaker.isin(ids).sum()),
                "hours": round(df[df.speaker.isin(ids)].duration.sum() / 3600, 3),
            }
            for name, ids in split.items()
        },
        "speakers": speakers,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "svarah_split_v1.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    for name, s in data["splits"].items():
        print(f"{name:5s} speakers={s['n_speakers']:3d} utts={s['utterances']:5d} h={s['hours']}")

    ls = pd.read_parquet(
        _download(LIBRISPEECH_REPO, LIBRISPEECH_FILE, LIBRISPEECH_REVISION), columns=["id"]
    )
    ids = sorted(random.Random(SEED).sample(sorted(ls["id"]), 500))
    meta = {
        "dataset": LIBRISPEECH_REPO,
        "revision": LIBRISPEECH_REVISION,
        "file": LIBRISPEECH_FILE,
        "seed": SEED,
        "ids": ids,
    }
    (OUT / "librispeech500_ids.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"librispeech: {len(ids)} of {len(ls)} test-clean ids fixed")


if __name__ == "__main__":
    main()
