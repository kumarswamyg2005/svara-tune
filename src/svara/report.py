"""Build reports/RESULTS.md and charts from every runs/*/results.json.

Rules enforced here: all results must share one decode-config hash (invariant 3) and carry
full provenance (invariant 5); every full run is included (invariant 6); qualitative examples
are a seeded random sample plus the worst/best 5 by error change (invariant 6); CIs come from
the speaker bootstrap and a CI that includes zero is called "not significant" (invariant 7).
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from svara.bootstrap import paired_bootstrap
from svara.data import ROOT
from svara.errors import substitution_pairs
from svara.policy import SEED, PolicyViolation

BASE = "openai/whisper-small"
TURBO = "openai/whisper-large-v3-turbo"
REQUIRED = ("run_id", "eval_set", "model_id", "wer", "wer_ci95", "decode_config_hash")
PROVENANCE = ("seed", "git_commit", "versions", "device", "dataset_revision")
TRAIN_RUN = "lora_small_r32_s42"

# DESIGN.md tokens. Grey vs teal fails the CVD check, so identity is also carried by marker
# fill (stock = open, ours = filled), a legend and direct labels.
GREY, TEAL, RED, INK, MUTED = "#8A8F98", "#2F9E8F", "#C8553D", "#1A1A1A", "#8A8F98"


def check_compatible(results: list[dict]) -> None:
    """Refuse to put results scored with different decode configs in one table."""
    hashes = {r["decode_config_hash"] for r in results}
    if len(hashes) > 1:
        detail = ", ".join(f"{r['run_id']}={r['decode_config_hash']}" for r in results)
        raise PolicyViolation(f"results use different decode configs; refusing: {detail}")


def check_provenance(results: list[dict]) -> None:
    """Invariant 5: a result without full provenance can't be reported."""
    for r in results:
        missing = [k for k in REQUIRED if k not in r]
        missing += [f"provenance.{k}" for k in PROVENANCE if k not in r.get("provenance", {})]
        if missing:
            raise PolicyViolation(f"{r.get('run_id')} lacks {missing}; cannot report it")


def load_runs(runs_dir: Path) -> dict:
    """{(eval_set, 'base'|'turbo'|'ours'): (results, predictions)} for full (unlimited) runs."""
    out = {}
    results = []
    for p in sorted(Path(runs_dir).glob("*/results.json")):
        r = json.loads(p.read_text())
        if r["provenance"].get("limit"):
            continue  # smoke/debug runs on a subset never enter the report
        results.append(r)
        kind = "ours" if r.get("adapter") else {BASE: "base", TURBO: "turbo"}.get(r["model_id"])
        if kind is None:
            raise PolicyViolation(f"unexpected model in {p}; add it to report.py, don't drop it")
        preds = [json.loads(x) for x in (p.parent / "predictions.jsonl").read_text().splitlines()]
        key = (r["eval_set"], kind)
        if key in out:  # invariant 6: never let one result silently replace another
            raise PolicyViolation(f"two results for {key}: {out[key][0]['run_id']}, {r['run_id']}")
        out[key] = (r, preds)
    check_compatible(results)
    check_provenance(results)
    return out


# ---------- formatting ----------


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pp(x: float) -> str:
    return f"{100 * x:+.1f} pts"


def wer_cell(r: dict) -> str:
    lo, hi = r["wer_ci95"]
    return f"{pct(r['wer'])} ({pct(lo)}–{pct(hi)})"


def verdict(d: dict) -> str:
    if not d["significant"]:
        return "not significant"
    return "significant, better" if d["delta"] < 0 else "significant, worse"


def table(header: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def short(s: str, n: int = 160) -> str:
    s = " ".join((s or "").split()).replace("|", "/")
    return s if len(s) <= n else s[: n - 1] + "…"


# ---------- analyses ----------


def group_rows(base_preds, ours_preds, field):
    by_id = {p["id"]: p for p in ours_preds}
    groups = defaultdict(lambda: {"b": 0, "o": 0, "n": 0, "spk": set()})
    for p in base_preds:
        g = groups[p.get(field, "unknown")]
        g["b"] += p["errors"]
        g["o"] += by_id[p["id"]]["errors"]
        g["n"] += p["n_ref"]
        g["spk"].add(p["speaker"])
    return {
        k: {"base": v["b"] / v["n"], "ours": v["o"] / v["n"], "words": v["n"], "spk": len(v["spk"])}
        for k, v in groups.items()
    }


def edit_totals(preds):
    return {k: sum(p[k] for p in preds) for k in ("sub", "del", "ins")}


def examples(base_preds, ours_preds):
    """Seeded random 10, then the 5 worst and 5 best by error change (ours - stock)."""
    by_id = {p["id"]: p for p in ours_preds}
    pairs = [(b, by_id[b["id"]]) for b in sorted(base_preds, key=lambda p: p["id"])]
    sample = random.Random(SEED).sample(pairs, 10)
    ranked = sorted(pairs, key=lambda bo: (bo[1]["errors"] - bo[0]["errors"], bo[0]["id"]))
    return (
        [("random", *x) for x in sample]
        + [("worst", *x) for x in ranked[::-1][:5]]
        + [("best", *x) for x in ranked[:5]]
    )


def without_loops(base_preds, ours_preds):
    """Post-hoc: drop utterances flagged as hallucination by EITHER system, re-score both."""
    flagged = {p["id"] for p in base_preds + ours_preds if p["hallucination"]}
    b = [p for p in base_preds if p["id"] not in flagged]
    o = [p for p in ours_preds if p["id"] not in flagged]
    return flagged, paired_bootstrap(b, o)


# ---------- charts ----------


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "axes.edgecolor": "#D0D3D8",
            "axes.labelcolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#4A4F57",
            "ytick.color": "#4A4F57",
            "grid.color": "#ECEEF1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
            "svg.hashsalt": "svara-tune",  # stable SVG ids, so re-running gives identical files
        }
    )
    return plt


def _save(fig, out_dir: Path, name: str):
    for ext in ("png", "svg"):
        meta = {"Date": None} if ext == "svg" else {}
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight", metadata=meta)


def chart_groups(rows: dict, title: str, out_dir: Path, name: str):
    plt = _style()
    items = sorted(rows.items(), key=lambda kv: kv[1]["base"])
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(items) + 1.4))
    for y, (_, v) in enumerate(items):
        worse = v["ours"] > v["base"]
        ax.plot(
            [v["base"] * 100, v["ours"] * 100],
            [y, y],
            color=RED if worse else "#B8BCC3",
            lw=1.5,
            zorder=1,
        )
        ax.scatter(v["base"] * 100, y, s=46, facecolor="white", edgecolor=GREY, lw=2, zorder=2)
        ax.scatter(v["ours"] * 100, y, s=46, color=TEAL, edgecolor="white", lw=1.5, zorder=3)
    labels = [f"{g}  ({v['spk']} spk)" for g, v in items]
    ax.set_yticks(range(len(items)), labels)
    ax.set_xlabel("WER on Svarah test (%)")
    ax.grid(axis="x")
    ax.set_xlim(left=0)
    ax.set_title(title)
    ax.scatter([], [], s=46, facecolor="white", edgecolor=GREY, lw=2, label="stock whisper-small")
    ax.scatter([], [], s=46, color=TEAL, label="whisper-small + LoRA (ours)")
    ax.plot([], [], color=RED, lw=1.5, label="ours worse")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    _save(fig, out_dir, name)
    plt.close(fig)


def chart_ci(rows: list[tuple[str, dict]], out_dir: Path):
    plt = _style()
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.3))
    for y, (_, d) in enumerate(rows[::-1]):
        color = TEAL if d["significant"] and d["delta"] < 0 else RED if d["significant"] else GREY
        ax.plot(
            [d["delta_lo"] * 100, d["delta_hi"] * 100],
            [y, y],
            color=color,
            lw=2.5,
            solid_capstyle="round",
        )
        ax.scatter(d["delta"] * 100, y, s=40, color=color, zorder=3, edgecolor="white", lw=1.5)
        ax.annotate(
            f"{pp(d['delta'])}  {verdict(d)}",
            (max(d["delta_hi"], 0) * 100, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlabel("WER change, ours minus reference (percentage points; left = ours better)")
    ax.grid(axis="x")
    lo = min(d["delta_lo"] for _, d in rows) * 100
    hi = max(d["delta_hi"] for _, d in rows) * 100
    ax.set_xlim(min(lo, 0) - 1, max(hi, 0) + 7)
    ax.set_title(
        "Only val (used to pick the checkpoint) shows a clear gain; test does not\n"
        "95% speaker-bootstrap CIs, 1000 resamples"
    )
    _save(fig, out_dir, "ci_wer_change")
    plt.close(fig)


def chart_training(log_rows: list[dict], stock_val: float, out_dir: Path):
    plt = _style()
    pts = [(int(r["step"]), float(r["val_wer"]) * 100) for r in log_rows if r["val_wer"]]
    best = min(pts, key=lambda p: p[1])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(*zip(*pts, strict=True), color=TEAL, lw=2, marker="o", ms=5, label="LoRA, val WER")
    ax.axhline(stock_val * 100, color=GREY, lw=1.5, ls=(0, (4, 3)), label="stock whisper-small")
    ax.annotate(
        "stock whisper-small",
        (pts[0][0], stock_val * 100),
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=8.5,
        color="#4A4F57",
    )
    ax.axvline(best[0], ymin=0, ymax=0.06, color=INK, lw=1.5)
    ax.annotate(
        f"best checkpoint, step {best[0]}: {best[1]:.1f}%",
        best,
        xytext=(-6, -16),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        color=INK,
    )
    ax.set_xlabel("training step (effective batch 32)")
    ax.set_ylabel("val WER (%)")
    ax.set_ylim(0, max(stock_val * 100, max(p[1] for p in pts)) * 1.15)
    ax.grid(axis="y")
    ax.set_title(
        f"Val WER was below the stock model ({stock_val * 100:.1f}%) at every check; "
        f"lowest {best[1]:.1f}% at step {best[0]}\n"
        "Svarah val, 11 held-out speaker groups, 642 clips"
    )
    _save(fig, out_dir, "training_val_wer")
    plt.close(fig)


# ---------- report ----------

LOST_RUN = (
    "A first run with the same code and config (commit 24f8755, 13 Dec) ran in a Kaggle "
    "interactive session that ended before its files were saved. Only its printed summary "
    "lines survive: Svarah test WER 7.8% (95% CI 6.0–9.7%), LibriSpeech-500 WER 4.1% "
    "(3.4–4.8%). It is not in the tables because its predictions are gone and nothing "
    "about it can be checked, but it shows how much two runs of the same config can differ "
    "(7.8% vs 9.2% on test)."
)


def build(runs_dir: Path = ROOT / "runs", out: Path = ROOT / "reports") -> str:
    runs = load_runs(runs_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    def get(split, kind):
        return runs.get((split, kind), (None, None))

    tb, tb_p = get("test", "base")
    to, to_p = get("test", "ours")
    tt, _ = get("test", "turbo")
    summary = json.loads((runs_dir / TRAIN_RUN / "train_summary.json").read_text())
    split_info = json.loads((ROOT / "data/splits/svarah_split_v1.json").read_text())

    comps = []
    for split, ref, label in [
        ("test", "base", "test: ours vs stock small"),
        ("test", "turbo", "test: ours vs large-v3-turbo"),
        ("val", "base", "val: ours vs stock small *"),
        ("librispeech", "base", "LibriSpeech: ours vs stock small"),
    ]:
        if (split, ref) in runs and (split, "ours") in runs:
            comps.append((label, paired_bootstrap(runs[(split, ref)][1], runs[(split, "ours")][1])))
    head = comps[0][1]

    # ----- headline table
    def row(kind, name, params):
        cells = [name]
        for split in ("test", "shopping_mini", "librispeech"):
            r, _ = get(split, kind)
            cells.append(wer_cell(r) if r else "not recorded")
        return cells + [params]

    trained = summary["trainable_params"]
    headline = table(
        [
            "Model",
            "Svarah test WER (95% CI)",
            "Shopping-mini WER",
            "LibriSpeech-500 WER",
            "Params trained",
        ],
        [
            row("base", "whisper-small, zero-shot", "0"),
            row("turbo", "whisper-large-v3-turbo, zero-shot", "0"),
            row(
                "ours",
                "**whisper-small + LoRA (ours)**",
                f"{trained / 1e6:.1f}M ({100 * trained / summary['total_params']:.1f}%)",
            ),
        ],
    )

    comp_table = table(
        [
            "Comparison",
            "Reference WER",
            "Ours WER",
            "Change (95% CI)",
            "Relative change (95% CI)",
            "Verdict",
        ],
        [
            [
                label,
                pct(d["base_wer"]),
                pct(d["ours_wer"]),
                f"{pp(d['delta'])} ({pp(d['delta_lo'])} to {pp(d['delta_hi'])})",
                f"{100 * d['rel_delta']:+.1f}% "
                f"({100 * d['rel_lo']:+.1f}% to {100 * d['rel_hi']:+.1f}%)",
                verdict(d),
            ]
            for label, d in comps
        ],
        "lrrrrl",
    )

    # ----- breakdowns
    langs = group_rows(tb_p, to_p, "primary_language")
    genders = group_rows(tb_p, to_p, "gender")
    ages = group_rows(tb_p, to_p, "age-group")

    def group_table(rows):
        return table(
            ["Group", "Test speakers", "Words", "Stock", "Ours", "Change", "Note"],
            [
                [
                    g,
                    v["spk"],
                    v["words"],
                    pct(v["base"]),
                    pct(v["ours"]),
                    pp(v["ours"] - v["base"]),
                    "" if v["spk"] >= 3 else "< 3 speakers: unreliable",
                ]
                for g, v in sorted(rows.items(), key=lambda kv: -kv[1]["words"])
            ],
            "lrrrrrl",
        )

    worse = sorted(
        (g for g, v in langs.items() if v["ours"] > v["base"]), key=lambda g: -langs[g]["base"]
    )
    chart_groups(
        langs,
        f"WER fell for {sum(v['ours'] < v['base'] for v in langs.values())} of {len(langs)} "
        f"native languages; rose for {', '.join(worse) or 'none'}\n"
        f"Svarah test, {tb['n_speakers']} speaker groups; 1–2 speakers per language, "
        "so each row is one or two people",
        figs,
        "groups_language",
    )
    chart_groups(
        genders,
        f"By gender, Svarah test ({tb['n_speakers']} speaker groups)",
        figs,
        "groups_gender",
    )
    chart_ci(comps, figs)
    log_rows = list(csv.DictReader(open(runs_dir / TRAIN_RUN / "train_log.csv")))
    chart_training(log_rows, runs[("val", "base")][0]["wer"], figs)

    # ----- errors
    sb, so = (
        substitution_pairs([p["ref"] for p in tb_p], [p["hyp"] for p in tb_p]),
        substitution_pairs([p["ref"] for p in to_p], [p["hyp"] for p in to_p]),
    )
    subs = table(
        ["#", "Stock: reference → output", "n", "Ours: reference → output", "n"],
        [
            [i + 1, f"{a[0][0]} → {a[0][1]}", a[1], f"{b[0][0]} → {b[0][1]}", b[1]]
            for i, (a, b) in enumerate(zip(sb.most_common(20), so.most_common(20), strict=False))
        ],
        "rlrlr",
    )
    eb, eo = edit_totals(tb_p), edit_totals(to_p)
    edits = table(
        ["Error type (test)", "Stock", "Ours"],
        [
            ["substitutions", eb["sub"], eo["sub"]],
            ["deletions", eb["del"], eo["del"]],
            ["insertions", eb["ins"], eo["ins"]],
            [
                "hallucinated outputs (> 2x reference length or a 4-gram repeated 3+ times)",
                tb["n_hallucinations"],
                to["n_hallucinations"],
            ],
        ],
    )
    by_id = {p["id"]: p for p in to_p}
    loops = sorted(
        (p for p in tb_p if p["hallucination"] or by_id[p["id"]]["hallucination"]),
        key=lambda p: -max(p["errors"], by_id[p["id"]]["errors"]),
    )
    loop_table = table(
        ["Clip", "Ref words", "Stock errors", "Ours errors", "Flagged in", "Reference"],
        [
            [
                f"`{p['id']}`",
                p["n_ref"],
                p["errors"],
                by_id[p["id"]]["errors"],
                "+".join(
                    n
                    for n, f in [
                        ("stock", p["hallucination"]),
                        ("ours", by_id[p["id"]]["hallucination"]),
                    ]
                    if f
                ),
                short(p["ref"], 60),
            ]
            for p in loops
        ],
        "lrrrll",
    )
    flagged, clean = without_loops(tb_p, to_p)
    words_total = sum(p["n_ref"] for p in tb_p)
    worst = max(loops, key=lambda p: by_id[p["id"]]["errors"]) if loops else None

    worst_b = max(loops, key=lambda p: p["errors"]) if loops else None
    worst_line = (
        f"The worst loop for each model costs about the same: {worst_b['errors']} errors for "
        f"stock and {by_id[worst['id']]['errors']} for ours, so in the totals they nearly cancel. "
        "What they do is make the per-speaker error rates very uneven, which is why the test CI "
        "is so wide."
        if worst
        else ""
    )
    sanity = list(csv.DictReader(open(runs_dir / "sanity_50" / "train_log.csv")))
    s_loss = [float(r["train_loss"]) for r in sanity if r["train_loss"]]
    s_wer = [float(r["val_wer"]) for r in sanity if r["val_wer"]]

    ex = examples(tb_p, to_p)
    ex_table = table(
        ["Kind", "Errors stock → ours", "Reference", "Stock", "Ours"],
        [
            [k, f"{b['errors']} → {o['errors']}", short(b["ref"]), short(b["hyp"]), short(o["hyp"])]
            for k, b, o in ex
        ],
        "lrlll",
    )

    dirty_note = (
        "The results are stamped `-dirty` because the commit check at the time also counted "
        "the run's own untracked output files in `runs/`; it now ignores untracked files."
        if tb["provenance"]["git_commit"].endswith("-dirty")
        else ""
    )
    fl = split_info["filter"]
    s = split_info["splits"]
    md = f"""# Results: whisper-small + LoRA on Indian-accented English

Every number below is produced by `uv run python scripts/report.py` from the committed
`runs/*/results.json` and `predictions.jsonl` files. All runs used the same decoding
(config hash `{tb["decode_config_hash"]}`: English, transcribe, greedy, no timestamps,
max 225 new tokens), the same Whisper `EnglishTextNormalizer`, and the same clips. All models
were run on a Kaggle Tesla T4 in fp16 (git commit `{tb["provenance"]["git_commit"][:7]}`).
{dirty_note}

## Summary

On {tb["n_speakers"]} held-out speaker groups ({tb["n_utterances"]} clips, {tb["hours"]} h) of
Svarah, WER went from **{pct(head["base_wer"])} to {pct(head["ours_wer"])}**, a change of
{pp(head["delta"])} (95% CI {pp(head["delta_lo"])} to {pp(head["delta_hi"])}).
**This drop is {verdict(head)}.** On the validation speakers, which were used to choose the
checkpoint, the drop is larger and does not cross zero. General English got worse: LibriSpeech
WER rose from {pct(runs[("librispeech", "base")][0]["wer"])} to
{pct(runs[("librispeech", "ours")][0]["wer"])}. Stock whisper-large-v3-turbo, a model about
3x larger, scores {pct(tt["wer"])} on the same test set.

The test CI is wide partly because of a few clips where a model got stuck repeating itself;
see [Repetition loops](#repetition-loops-dominate-the-test-uncertainty).

## 1. Headline

{headline}

Shopping-mini (40–80 clips of shopping queries with Indian brand names) was not recorded in
time, so that column is empty rather than estimated.

![WER change with 95% CIs](figures/ci_wer_change.png)

## 2. Change relative to the references

{comp_table}

\\* Val was used to pick the best checkpoint (step {summary["best_checkpoint"].rsplit("-", 1)[-1]}
of {summary["global_step"]}), so its gain is optimistic. Test was never used for any decision.
A change whose CI includes zero is reported as "not significant".

## 3. Breakdown on Svarah test

There is no speaker id in Svarah, so a "speaker" here is a pseudo-speaker built from the
dataset's demographic fields ([ADR-0002](../docs/adr/0002-speaker-disjoint-split.md)). Svarah
has no read-vs-spontaneous label, so that breakdown is not possible.

**By native language.** Every language has only 1–2 test speakers, so each row is one or two
people, not an accent group. Read these as anecdotes.

{group_table(langs)}

![Per-language WER](figures/groups_language.png)

**By gender**

{group_table(genders)}

**By age group**

{group_table(ages)}

## 4. Error analysis (Svarah test)

{edits}

### Repetition loops dominate the test uncertainty

Greedy decoding has no guard against repetition loops. When a model loops, one short clip can
add 200+ insertions, which is more than 1.5 WER points of a {words_total:,}-word test set.
Both models do it on different clips:

{loop_table}

{worst_line}

*Post-hoc check, not the headline:* removing the {len(flagged)} clips flagged in either system
gives stock {pct(clean["base_wer"])} vs ours {pct(clean["ours_wer"])}, change {pp(clean["delta"])}
(95% CI {pp(clean["delta_lo"])} to {pp(clean["delta_hi"])}), **{verdict(clean)}**. This was
decided after seeing the test results, so it is a diagnostic only. The fix that would be
decided in advance is a repetition guard in decoding (e.g. a compression-ratio check with
temperature fallback, as Whisper's own long-form decoder does) applied to every model, then
everything re-run.

### Top 20 word substitutions

Normalized text, so casing and punctuation differences are not counted.

{subs}

## 5. Examples

Not hand-picked: 10 clips drawn at random (seed {SEED}), then the 5 clips where ours lost
the most and the 5 where it gained the most, by error count.

{ex_table}

## 6. Training

{summary["trainable_params"]:,} of {summary["total_params"]:,} parameters trained
({100 * summary["trainable_params"] / summary["total_params"]:.2f}%): LoRA r=32, alpha=64 on
q/k/v/out and fc1/fc2 in every layer. 900 steps (6 epochs) at effective batch 32, learning rate
5e-4 with linear decay; val WER every 100 steps; best = step
{summary["best_checkpoint"].rsplit("-", 1)[-1]}. A 50-step sanity run came first (train loss
{s_loss[0]:.2f} → {s_loss[-1]:.2f}, val WER {pct(s_wer[-1])}).

![Val WER by step](figures/training_val_wer.png)

## 7. Limitations

- **Small test set.** {s["test"]["n_speakers"]} speaker groups, {s["test"]["hours"]} h. CIs on
  test are about 8 points wide, so only a large effect could reach significance.
- **Pseudo-speakers.** Svarah has no speaker ids. Speakers were reconstructed from 8
  demographic fields (115 combinations; 111 groups after merging near-duplicates, vs 117
  speakers on the dataset card). Someone whose metadata differs in 2+ fields could appear as
  two groups, possibly in different splits. Unlikely, but not ruled out.
- **Little training data.** {s["train"]["hours"]} h from {s["train"]["n_speakers"]} speaker groups.
- **One seed.** Training on a GPU is not bit-for-bit repeatable, and the run-to-run spread
  looks large (see below). A proper claim needs 3+ seeds.
- **Lost first run.** {LOST_RUN}
- **Forgetting.** LoRA made LibriSpeech worse by {pp(comps[-1][1]["delta"])}, and that rise is
  significant. Mixing some general English into training, a smaller rank, or fewer steps might
  reduce it; not tried.
- **Greedy decoding loops.** See section 4. They add noise to every number here.
- **No read-vs-spontaneous label** in Svarah, so that breakdown is missing.
- **Shopping-mini not recorded**, so there is no in-domain (e-commerce) number.
- **Filtering.** {fl["too_long"]} Svarah clips over 30 s and {fl["empty_text"]} empty
  transcripts were dropped (out of {fl["input"]}); 3 of the 500 LibriSpeech clips are over
  30 s and were dropped for every model.
"""
    (out / "RESULTS.md").write_text(md)
    return md
