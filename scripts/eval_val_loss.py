"""Token-weighted held-out validation loss and perplexity for Joyce v1.

Reproduces the exact train/val split from joyce/train/run.py
(``load_from_disk(path).train_test_split(test_size=eval_fraction, seed=42)``,
which run.py only performs when ``eval_fraction > 0`` and the dataset holds
more than 100 examples) and consumes the label masks written by
joyce/train/prepare.py unchanged: labels == -100 mark user input, tool
responses, and tool definitions, and carry zero loss.

run.py disables Trainer-based eval because Unsloth materializes the full
[B, T, V] logits and OOMs on 8GB VRAM. This script instead runs a standard
batched HF forward pass under torch.no_grad() and accumulates cross-entropy
in chunks over flattened token positions, so at most ``chunk_size`` logit
rows are ever held in float32. The reported loss is the exact token-weighted
mean over the held-out rows:

    loss = sum(per-token CE) / count(labels != -100 after the causal shift)

where labels[t] is scored against logits[t-1] (so a label at position 0 is
never scored, exactly like HF's internal loss). Perplexity is exp(loss).

Usage:
    uv run python scripts/eval_val_loss.py \
        --model outputs/joyce-v1-merged --dataset data/tokenized
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_DATASET = Path("data/tokenized")
DEFAULT_MODEL = Path("outputs/joyce-v1-merged")

# run.py only splits off an eval set above this many examples.
MIN_SPLIT_SIZE = 100


def load_validation_split(
    dataset_path: str | Path,
    eval_fraction: float = 0.05,
    seed: int = 42,
) -> Dataset:
    """Load the held-out validation rows exactly as train() splits them.

    Mirrors joyce/train/run.py: the eval split only exists when
    ``eval_fraction > 0`` and the dataset has more than 100 examples
    (otherwise run.py trains on everything and nothing is held out).
    """
    dataset = load_from_disk(str(dataset_path))
    if eval_fraction <= 0:
        raise ValueError(
            f"eval_fraction must be > 0 to have a held-out split, got {eval_fraction}. "
            "run.py trains on the full dataset in that case; there is nothing to evaluate."
        )
    if len(dataset) <= MIN_SPLIT_SIZE:
        raise ValueError(
            f"dataset has {len(dataset)} examples; run.py only splits off an "
            f"eval set above {MIN_SPLIT_SIZE}, so there is no held-out split."
        )
    split = dataset.train_test_split(test_size=eval_fraction, seed=seed)
    return split["test"]


def collate_batch(rows: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch like the trainer's DataCollatorForSeq2Seq.

    input_ids → pad_token_id, attention_mask → 0, labels → -100.
    """
    max_len = max(len(row["input_ids"]) for row in rows)
    padded: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        n = len(row["input_ids"])
        pad = max_len - n
        padded["input_ids"].append(list(row["input_ids"]) + [pad_token_id] * pad)
        padded["attention_mask"].append(list(row["attention_mask"]) + [0] * pad)
        padded["labels"].append(list(row["labels"]) + [-100] * pad)
    return {key: torch.tensor(vals, dtype=torch.long) for key, vals in padded.items()}


def chunked_cross_entropy_sum(
    logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 4096,
) -> tuple[float, float]:
    """Sum cross-entropy over unmasked positions, in memory-bounded chunks.

    ``logits`` is [N, V] (flattened token positions), ``labels`` is [N] with
    -100 at masked positions. Returns (loss_sum, token_count). Only
    ``chunk_size`` logit rows are upcast to float32 at once, so peak memory
    stays bounded regardless of vocabulary size × total tokens.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    loss_sum = 0.0
    count = 0
    for start in range(0, logits.shape[0], chunk_size):
        stop = start + chunk_size
        chunk = logits[start:stop]
        targets = labels[start:stop]
        keep = targets != -100
        if keep.any():
            ce = F.cross_entropy(chunk[keep].to(torch.float32), targets[keep], reduction="sum")
            loss_sum += float(ce)
            count += int(keep.sum())
    return loss_sum, count


def _forward_logits(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run one forward pass and extract the logits tensor.

    Handles plain tensors (test mocks), HF model-output objects, and legacy
    tuple returns.
    """
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    if torch.is_tensor(out):
        return out
    if hasattr(out, "logits"):
        return out.logits
    return out[0]


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def evaluate_model(
    model: torch.nn.Module,
    rows: list[dict[str, list[int]]] | Dataset,
    pad_token_id: int,
    batch_size: int = 1,
    chunk_size: int = 4096,
) -> dict[str, float | int]:
    """Exact token-weighted validation loss + perplexity over ``rows``.

    Batches rows (right-padded like the training collator), runs the model
    under torch.no_grad(), shifts logits/labels by one (causal LM), and sums
    cross-entropy in chunks. The mean is weighted by unmasked token count,
    not by batch count, so it matches HF's token-weighted eval semantics.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    device = _model_device(model)
    model.eval()

    rows = list(rows)
    loss_sum = 0.0
    token_count = 0
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        batch = collate_batch(batch_rows, pad_token_id)
        batch = {key: tensor.to(device) for key, tensor in batch.items()}
        with torch.no_grad():
            logits = _forward_logits(model, batch)
        # Causal shift: logits[t-1] predicts labels[t]; labels[0] is never scored.
        shift_logits = logits[:, :-1, :]
        shift_labels = batch["labels"][:, 1:]
        flat_logits = shift_logits.reshape(-1, shift_logits.shape[-1])
        flat_labels = shift_labels.reshape(-1)
        chunk_sum, chunk_count = chunked_cross_entropy_sum(flat_logits, flat_labels, chunk_size)
        loss_sum += chunk_sum
        token_count += chunk_count

    if token_count == 0:
        raise ValueError("no unmasked tokens in the evaluation set; nothing to score")

    loss = loss_sum / token_count
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "num_examples": len(rows),
        "num_batches": math.ceil(len(rows) / batch_size),
        "num_tokens": token_count,
    }


def load_model(model_path: str, *, fourbit: bool = False, dtype: str = "auto") -> torch.nn.Module:
    """Load a checkpoint with standard transformers (no Unsloth), matching VLM/CausalLM class."""
    import transformers
    from transformers import AutoConfig

    from joyce._transformers_patch import patch_spawn_materialize

    patch_spawn_materialize()

    if dtype == "auto":
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    else:
        torch_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[dtype]

    cfg = AutoConfig.from_pretrained(model_path)
    archs = list(getattr(cfg, "architectures", None) or [])
    loader_cls = AutoModelForCausalLM
    if any(a.endswith("ForConditionalGeneration") for a in archs):
        loader_cls = getattr(transformers, "AutoModelForImageTextToText", AutoModelForCausalLM)

    if fourbit:
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        # Keep all 4-bit modules on cuda:0 so CUDA-only Gated DeltaNet / causal_conv1d
        # kernels never receive CPU-offloaded tensors under accelerate's device_map="auto".
        dmap: str | dict[str, int] = {"": 0} if torch.cuda.is_available() else "auto"
        model = loader_cls.from_pretrained(
            model_path, quantization_config=bnb_config, device_map=dmap
        )
    else:
        model = loader_cls.from_pretrained(
            model_path, torch_dtype=torch_dtype, device_map="auto"
        )
    model.eval()
    return model


def attach_adapter_strict(model: torch.nn.Module, adapter_path: str) -> torch.nn.Module:
    """Attach a PEFT LoRA adapter and fail loudly if any saved adapter tensors fail to bind."""
    from peft import PeftModel, load_peft_weights

    saved_weights = load_peft_weights(adapter_path)
    if not saved_weights:
        raise RuntimeError(f"Adapter at {adapter_path!r} contains no LoRA weights")

    peft_model = PeftModel.from_pretrained(model, adapter_path)
    # Verify non-zero trained LoRA_B weights actually attached (catches prefix mismatch such as
    # `model.language_model.layers` vs `model.layers` where PEFT silently leaves base weights).
    lora_b_params = [
        (n, p) for n, p in peft_model.named_parameters() if "lora_B" in n
    ]
    if not lora_b_params:
        raise RuntimeError(
            f"No LoRA_B parameters found after attaching adapter {adapter_path!r}"
        )
    nonzero_b = sum(1 for _, p in lora_b_params if float(p.detach().abs().max().item()) > 0.0)
    expected_b = sum(
        1
        for k, v in saved_weights.items()
        if "lora_B" in k and float(v.detach().abs().max().item()) > 0.0
    )
    if expected_b > 0 and nonzero_b < expected_b:
        raise RuntimeError(
            f"Adapter key mismatch loading {adapter_path!r}: only {nonzero_b}/{expected_b} "
            "non-zero LoRA_B tensors attached (check base model class / module prefix)."
        )
    peft_model.eval()
    return peft_model


def resolve_pad_token_id(tokenizer: object, explicit: int | None) -> int:
    """Pick the padding token: explicit override, else pad, else eos."""
    if explicit is not None:
        return explicit
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        raise ValueError(
            "tokenizer has neither pad_token_id nor eos_token_id; "
            "pass --pad-token-id explicitly"
        )
    return pad_token_id


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Token-weighted validation loss/perplexity on the exact "
            "train/val split used by joyce/train/run.py"
        )
    )
    parser.add_argument(
        "--model", default=str(DEFAULT_MODEL), help="Merged checkpoint dir or HF model id"
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="Optional LoRA adapter path; attaches to --model (the base model)",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--eval-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--pad-token-id", type=int, default=None)
    parser.add_argument(
        "--fourbit", action="store_true", help="Load in 4-bit NF4 (fits 8GB VRAM)"
    )
    parser.add_argument(
        "--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto"
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    print(f"Loading validation split from {args.dataset} "
          f"(test_size={args.eval_fraction}, seed={args.seed})")
    val = load_validation_split(args.dataset, args.eval_fraction, args.seed)
    print(f"Validation rows: {len(val)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, fourbit=args.fourbit, dtype=args.dtype)
    if args.adapter:
        model = attach_adapter_strict(model, args.adapter)

    pad_token_id = resolve_pad_token_id(tokenizer, args.pad_token_id)
    stats = evaluate_model(
        model,
        val,
        pad_token_id,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
    )

    print(f"Validation loss (token-weighted): {stats['loss']:.4f}")
    print(f"Perplexity:                       {stats['perplexity']:.4f}")
    print(f"Scored tokens:                    {stats['num_tokens']}")
    if args.output:
        with open(args.output, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
