"""QLoRA training with Unsloth + custom loss masking.

Uses Unsloth's FastLanguageModel for efficient 4-bit QLoRA on Qwen3.5-4B-Base.
The pre-tokenized dataset already has label masks (from prepare.py),
so we use the base Trainer (not SFTTrainer) to ensure our custom labels
are passed through without re-tokenization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    # Must precede the transformers/peft imports below for kernel patches.
    # Guarded so CPU-only CI (no unsloth) can still import this module;
    # train()/merge_and_save() raise a clear ImportError when it is missing.
    from unsloth import FastLanguageModel
except ModuleNotFoundError as exc:  # pragma: no cover - CPU-only environment
    if exc.name != "unsloth":
        raise
    FastLanguageModel = None

# Workaround for transformers v5 bug #43032 (4-bit loading OOMs because weights
# are materialized in bf16 on GPU before quantizing). Shared single source of
# truth with the inference harness; must run before the model is loaded.
from joyce._transformers_patch import patch_spawn_materialize
patch_spawn_materialize()

from datasets import load_from_disk
from peft import PeftModel
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from joyce.tokens import setup_tokenizer
from joyce.train import BASE_MODEL, MAX_SEQ_LEN

DEFAULT_DATASET = Path("data/tokenized")
DEFAULT_OUTPUT = Path("outputs/joyce-v1")


def train(
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    model_name: str = BASE_MODEL,
    epochs: int = 3,
    batch_size: int = 1,
    grad_accum: int = 16,
    lr: float = 2e-4,
    max_seq_len: int = MAX_SEQ_LEN,
    warmup_ratio: float = 0.05,
    max_steps: int = -1,
    lora_r: int = 32,
    lora_alpha: int = 64,
    weight_decay: float = 0.01,
    eval_fraction: float = 0.05,
) -> None:
    """Run QLoRA training."""
    if not 0 <= eval_fraction < 1:
        raise ValueError(f"eval_fraction must be in [0, 1), got {eval_fraction}")

    if FastLanguageModel is None:
        raise ImportError(
            "unsloth is not installed; QLoRA training requires it. "
            "Install the project with CUDA support (uv sync), then retry. "
            "See pyproject.toml for the CUDA-pinned torch index."
        )

    if dataset_path is None:
        dataset_path = DEFAULT_DATASET
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT

    # Load model with 4-bit quantization
    print(f"Loading model: {model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name,
        load_in_4bit=True,
        max_seq_length=max_seq_len,
    )

    # Qwen 3.5 is multimodal; unsloth may return a processor instead of a tokenizer.
    # Extract the actual tokenizer if so.
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer

    # Set up our special tokens
    setup_tokenizer(tokenizer)

    # Apply LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    # Load pre-tokenized dataset
    print(f"Loading dataset: {dataset_path}")
    dataset = load_from_disk(str(dataset_path))
    print(f"Dataset size: {len(dataset)}")

    # Split off eval set
    eval_dataset = None
    if eval_fraction > 0 and len(dataset) > 100:
        split = dataset.train_test_split(test_size=eval_fraction, seed=42)
        dataset = split["train"]
        eval_dataset = split["test"]
        print(f"Train: {len(dataset)}, eval: {len(eval_dataset)}")

    # Training config: use base Trainer to preserve our custom labels.
    # SFTTrainer may re-tokenize or overwrite the labels column.
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        optim="paged_adamw_8bit",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        max_steps=max_steps,
        seed=42,
        report_to="none",
        eval_strategy="no",  # eval OOMs on 8GB VRAM; Unsloth materializes full logits
        remove_unused_columns=False,
    )

    # Dataset rows are stored unpadded; the collator pads each batch to the
    # longest sequence in that batch (input_ids → pad_token_id, attention_mask
    # → 0, labels → -100).
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding="longest",
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        data_collator=collator,
    )

    print("Starting training...")
    trainer.train()

    # Save loss log for plotting
    log_path = Path(output_dir) / "train_log.json"
    with open(log_path, "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print(f"Training log saved to {log_path}")

    # Save adapter
    print(f"Saving adapter to {output_dir}")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print("Done.")


def merge_and_save(
    adapter_path: str | Path,
    output_path: str | Path,
    model_name: str = BASE_MODEL,
    max_seq_len: int = MAX_SEQ_LEN,
) -> None:
    """Merge LoRA adapter with base model and save.

    Loads the base model in full precision (not 4-bit) so the merge
    doesn't bake in quantization noise.
    """
    if FastLanguageModel is None:
        raise ImportError(
            "unsloth is not installed; merging requires it. "
            "Install the project with CUDA support (uv sync), then retry. "
            "See pyproject.toml for the CUDA-pinned torch index."
        )

    print("Loading base model in full precision on CPU for clean merge...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name,
        load_in_4bit=False,
        max_seq_length=max_seq_len,
        device_map="cpu",
    )
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    setup_tokenizer(tokenizer)

    # Load and merge adapter weights
    print(f"Loading adapter from {adapter_path}")
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model = model.merge_and_unload()

    print(f"Saving merged model to {output_path}")
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or merge Joyce model")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- train subcommand ---
    train_p = subparsers.add_parser("train", help="Run QLoRA training")
    train_p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    train_p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    train_p.add_argument("--model", default=BASE_MODEL)
    train_p.add_argument("--epochs", type=int, default=3)
    train_p.add_argument("--batch-size", type=int, default=1)
    train_p.add_argument("--grad-accum", type=int, default=16)
    train_p.add_argument("--lr", type=float, default=2e-4)
    train_p.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    train_p.add_argument(
        "--max-steps", type=int, default=-1, help="If >0, override epochs with step count"
    )
    train_p.add_argument("--lora-r", type=int, default=32)
    train_p.add_argument("--lora-alpha", type=int, default=64)
    train_p.add_argument("--weight-decay", type=float, default=0.01)
    train_p.add_argument("--eval-fraction", type=float, default=0.05)
    train_p.add_argument("--warmup-ratio", type=float, default=0.05)

    # --- merge subcommand ---
    merge_p = subparsers.add_parser("merge", help="Merge LoRA adapter with base model")
    merge_p.add_argument("--adapter", required=True, help="Path to LoRA adapter directory")
    merge_p.add_argument("--output", required=True, help="Path for merged model output")
    merge_p.add_argument("--model", default=BASE_MODEL)
    merge_p.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)

    args = parser.parse_args()

    if args.command == "train":
        train(
            dataset_path=args.dataset,
            output_dir=args.output,
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            max_steps=args.max_steps,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            weight_decay=args.weight_decay,
            eval_fraction=args.eval_fraction,
            warmup_ratio=args.warmup_ratio,
        )
    elif args.command == "merge":
        merge_and_save(
            adapter_path=args.adapter,
            output_path=args.output,
            model_name=args.model,
            max_seq_len=args.max_seq_len,
        )
