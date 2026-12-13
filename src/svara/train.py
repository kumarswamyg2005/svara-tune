"""LoRA fine-tune of Whisper with Seq2SeqTrainer. Reads train and val only (invariant 2);
the best checkpoint is chosen by val WER computed with metrics.compute_wer (invariant 4)."""

import csv
import dataclasses
import json
from pathlib import Path

import torch
import yaml

from svara.data import ROOT, decode_rows, load_split_rows
from svara.decode import decode_config
from svara.metrics import compute_wer
from svara.policy import assert_train_split

SPLIT_FILE = ROOT / "data/splits/svarah_split_v1.json"


@dataclasses.dataclass
class TrainConfig:
    run_id: str
    model_id: str
    seed: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    learning_rate: float
    warmup_steps: int
    per_device_batch_size: int
    grad_accum_steps: int
    num_epochs: float
    eval_steps: int
    early_stopping_patience: int
    mask_time_prob: float
    max_label_tokens: int
    max_steps: int = -1
    max_train_samples: int | None = None
    max_val_samples: int | None = None

    @classmethod
    def from_yaml(cls, path, **overrides):
        data = yaml.safe_load(Path(path).read_text())
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)


def load_rows(split: str, limit: int | None) -> list[dict]:
    assert_train_split(split)
    rows = load_split_rows(split, SPLIT_FILE)
    if limit:
        rows = rows[:limit]
    return [{"array": r["array"], "text": r["text"]} for r in decode_rows(rows)]


class Collator:
    """Audio -> log-mel features; text -> label ids with the English/transcribe prefix, padding
    masked with -100. The decoder start token is dropped because the model prepends it."""

    def __init__(self, processor, max_label_tokens):
        self.p, self.max_len = processor, max_label_tokens
        self.p.tokenizer.set_prefix_tokens(
            language="en", task="transcribe", predict_timestamps=False
        )

    def __call__(self, batch):
        feats = self.p.feature_extractor(
            [b["array"] for b in batch], sampling_rate=16_000, return_tensors="pt"
        ).input_features
        tok = self.p.tokenizer(
            [b["text"] for b in batch],
            truncation=True,
            max_length=self.max_len,
            padding=True,
            return_tensors="pt",
        )
        labels = tok.input_ids.masked_fill(tok.attention_mask.ne(1), -100)
        start = self.p.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if (labels[:, 0] == start).all():
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}


class CsvLog:
    """TrainerCallback writing step, train loss, val loss, val WER to train_log.csv."""

    def __init__(self, path):
        from transformers import TrainerCallback

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "epoch", "train_loss", "val_loss", "val_wer", "lr"])
        outer = self

        class _CB(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                logs = logs or {}
                row = [
                    state.global_step,
                    round(state.epoch or 0, 3),
                    logs.get("loss"),
                    logs.get("eval_loss"),
                    logs.get("eval_wer"),
                    logs.get("learning_rate"),
                ]
                if any(v is not None for v in row[2:5]):
                    with open(outer.path, "a", newline="") as f:
                        csv.writer(f).writerow(row)

        self.callback = _CB()


def train(cfg: TrainConfig) -> Path:
    from peft import LoraConfig, get_peft_model
    from transformers import (
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        set_seed,
    )

    set_seed(cfg.seed)
    out = ROOT / "runs" / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))

    processor = WhisperProcessor.from_pretrained(cfg.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.model_id)
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = cfg.mask_time_prob
    model.config.use_cache = False
    dc = decode_config()  # val decoding during training uses the same settings as evaluation
    gen = model.generation_config
    gen.language, gen.task, gen.forced_decoder_ids = dc["language"], dc["task"], None
    gen.num_beams, gen.do_sample, gen.max_new_tokens = dc["num_beams"], False, dc["max_new_tokens"]
    gen.return_timestamps = dc["return_timestamps"]

    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            bias="none",
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    train_rows = load_rows("train", cfg.max_train_samples)
    val_rows = load_rows("val", cfg.max_val_samples)
    print(f"train clips={len(train_rows)}  val clips={len(val_rows)}")

    def compute_metrics(pred):
        ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(ids, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": compute_wer(refs, hyps)}

    args = Seq2SeqTrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        num_train_epochs=cfg.num_epochs,
        max_steps=cfg.max_steps,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        logging_steps=10,
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
        seed=cfg.seed,
        dataloader_num_workers=2,
    )
    log = CsvLog(out / "train_log.csv")
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=Collator(processor, cfg.max_label_tokens),
        compute_metrics=compute_metrics,
        callbacks=[log.callback, EarlyStoppingCallback(cfg.early_stopping_patience)],
    )
    try:
        trainer.train()
    except torch.cuda.OutOfMemoryError:
        b, g = cfg.per_device_batch_size, cfg.grad_accum_steps
        print(
            f"CUDA out of memory at per_device_batch_size={b}, grad_accum_steps={g}. "
            f"Try per_device_batch_size={b // 2}, grad_accum_steps={g * 2} (same effective "
            "batch). Nothing was changed automatically."
        )
        raise SystemExit(1) from None

    adapter_dir = out / "adapter"
    trainer.model.save_pretrained(adapter_dir)  # best-val checkpoint (load_best_model_at_end)
    processor.save_pretrained(adapter_dir)
    summary = {
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_val_wer": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
        "trainable_params": trainable,
        "total_params": total,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return adapter_dir


def check_sanity(run_dir: Path, baseline_results: Path) -> list[str]:
    """Gate before the full run: train loss must fall, and val WER must not blow up relative to
    the stock model's val WER (from evaluate.py). Returns a list of problems (empty = pass)."""
    rows = list(csv.DictReader(open(Path(run_dir) / "train_log.csv")))
    losses = [float(r["train_loss"]) for r in rows if r["train_loss"]]
    wers = [float(r["val_wer"]) for r in rows if r["val_wer"]]
    base = json.loads(Path(baseline_results).read_text())["wer"]
    print(f"sanity: train loss {losses}  val WER {wers}  stock val WER {base:.4f}")
    problems = []
    if len(losses) < 2 or losses[-1] >= losses[0]:
        problems.append(f"train loss did not fall: {losses}")
    if not wers or wers[-1] > 1.2 * base:
        problems.append(f"val WER {wers[-1:] or 'missing'} vs stock {base:.4f} (> 1.2x)")
    return problems
