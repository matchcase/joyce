"""CLI entrypoint: run training (prepare data + QLoRA fine-tune)."""

from __future__ import annotations

import argparse
from pathlib import Path

from joyce.train import BASE_MODEL, MAX_SEQ_LEN
from joyce.train.run import train  # unsloth must load before transformers


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Joyce model")
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip tokenization (use existing tokenized dataset)",
    )
    parser.add_argument(
        "--processed-path",
        type=Path,
        default=Path("data/processed/stream_examples.jsonl"),
    )
    parser.add_argument("--tokenized-path", type=Path, default=Path("data/tokenized"))
    parser.add_argument("--output", type=Path, default=Path("outputs/joyce-v1"))
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="If >0, override epochs with step count (for validation runs)",
    )
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-fraction", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    args = parser.parse_args()

    # Step 1: Prepare tokenized dataset
    if not args.skip_prepare:
        print("=" * 60)
        print("Step 1: Preparing tokenized dataset")
        print("=" * 60)
        from joyce.train.prepare import prepare_dataset

        prepare_dataset(
            input_path=args.processed_path,
            output_path=args.tokenized_path,
            max_seq_len=args.max_seq_len,
            model_name=args.model,
        )
    else:
        print("Skipping preparation (--skip-prepare)")

    # Step 2: Train
    print("\n" + "=" * 60)
    print("Step 2: QLoRA training")
    print("=" * 60)
    train(
        dataset_path=args.tokenized_path,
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


if __name__ == "__main__":
    main()
