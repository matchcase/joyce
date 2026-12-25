"""Tokenize stream-format JSONL into a training-ready HuggingFace Dataset.

Builds label masks: -100 for the <user>…</user>, <tool_response>…
</tool_response>, and <tools>…</tools> blocks (input the model shouldn't learn
to produce). Standard causal LM loss on everything else (thinking, <say>,
speech content, </say>, afterthoughts, and tool calls).
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from joyce.tokens import (
    TOKEN_MAP,
    encode_stream,
    setup_tokenizer,
)
from joyce.train import BASE_MODEL, MAX_SEQ_LEN

DEFAULT_INPUT = Path("data/processed/stream_examples.jsonl")
DEFAULT_OUTPUT = Path("data/tokenized")


def build_labels(input_ids: list[int]) -> list[int]:
    """Build label mask for a tokenized stream sequence.

    Sets labels to -100 for:
      - The <user> token itself
      - All tokens between <user> and </user> (the user's message)
      - The </user> token itself
      - The <tool_response> token itself
      - All tokens between <tool_response> and </tool_response>
      - The </tool_response> token itself
      - The <tools> token itself
      - All tokens between <tools> and </tools> (tool definitions)
      - The </tools> token itself

    Everything else keeps its input_id as the label (standard causal LM).

    Raises RuntimeError if setup_tokenizer() has not been called.
    Raises ValueError if an unclosed masked block is detected.
    """
    if not TOKEN_MAP:
        raise RuntimeError("Call setup_tokenizer() before build_labels().")

    user_id = TOKEN_MAP["<user>"]
    end_user_id = TOKEN_MAP["</user>"]
    tool_response_id = TOKEN_MAP["<tool_response>"]
    end_tool_response_id = TOKEN_MAP["</tool_response>"]
    tools_id = TOKEN_MAP["<tools>"]
    end_tools_id = TOKEN_MAP["</tools>"]

    labels = list(input_ids)
    in_user = False
    in_tool_response = False
    in_tools = False

    for i, tid in enumerate(input_ids):
        if tid == user_id:
            labels[i] = -100
            in_user = True
        elif tid == end_user_id:
            labels[i] = -100
            in_user = False
        elif tid == tool_response_id:
            labels[i] = -100
            in_tool_response = True
        elif tid == end_tool_response_id:
            labels[i] = -100
            in_tool_response = False
        elif tid == tools_id:
            labels[i] = -100
            in_tools = True
        elif tid == end_tools_id:
            labels[i] = -100
            in_tools = False
        elif in_user or in_tool_response or in_tools:
            labels[i] = -100

    if in_user:
        raise ValueError(
            "Unclosed <user> block in input_ids; missing </user>. "
            "All tokens after <user> would be masked to -100."
        )
    if in_tool_response:
        raise ValueError(
            "Unclosed <tool_response> block in input_ids; missing </tool_response>. "
            "All tokens after <tool_response> would be masked to -100."
        )
    if in_tools:
        raise ValueError(
            "Unclosed <tools> block in input_ids; missing </tools>. "
            "All tokens after <tools> would be masked to -100."
        )

    return labels


def prepare_dataset(
    input_path: Path | None = None,
    output_path: Path | None = None,
    max_seq_len: int = MAX_SEQ_LEN,
    model_name: str = BASE_MODEL,
) -> Dataset:
    """Tokenize all examples and save as an Arrow dataset.

    Returns the HuggingFace Dataset.
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    if output_path is None:
        output_path = DEFAULT_OUTPUT

    # Validate input
    if not Path(input_path).exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}. "
            f"Run the data generation pipeline first (scripts/generate_data.py)."
        )

    # Load tokenizer and set up special tokens
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Qwen3.5 multimodal: unwrap processor → tokenizer if needed.
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    setup_tokenizer(tokenizer)

    # Load examples, deduplicating by ID (safe for crash-resume scenarios)
    seen_ids: set[str] = set()
    examples = []
    with open(input_path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue  # skip corrupt lines from mid-write crashes
            eid = obj.get("id", "")
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            examples.append(obj)
    print(f"Loaded {len(examples)} examples")

    # Tokenize. Examples are stored unpadded; the trainer's data collator
    # pads each batch dynamically, which avoids ballooning the on-disk dataset
    # and stops the model from computing attention over thousands of pad
    # tokens per row.
    all_input_ids = []
    all_labels = []
    all_attention_mask = []
    skipped = 0

    for example in tqdm(examples, desc="Tokenizing"):
        text = example["text"]
        ids = encode_stream(text, tokenizer)

        if len(ids) > max_seq_len:
            skipped += 1
            continue

        try:
            labels = build_labels(ids)
        except ValueError as e:
            print(f"  Skipping {example.get('id', '?')}: {e}")
            skipped += 1
            continue

        all_input_ids.append(ids)
        all_labels.append(labels)
        all_attention_mask.append([1] * len(ids))

    print(f"Tokenized: {len(all_input_ids)}, skipped (too long): {skipped}")

    if not all_input_ids:
        raise ValueError(
            f"No examples survived tokenization. All {skipped} examples "
            f"exceeded max_seq_len={max_seq_len}. Consider increasing max_seq_len "
            f"or generating shorter examples."
        )

    # Build Dataset
    ds = Dataset.from_dict(
        {
            "input_ids": all_input_ids,
            "labels": all_labels,
            "attention_mask": all_attention_mask,
        }
    )
    # Save
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(output_path))
    print(f"Saved to {output_path} ({len(ds)} examples)")

    # Print stats
    masked = sum(sum(1 for lab in labels if lab == -100) for labels in all_labels)
    total = sum(len(labels) for labels in all_labels)
    print(f"Masked tokens: {masked}/{total} ({masked / max(total, 1) * 100:.1f}%)")

    return ds


if __name__ == "__main__":
    prepare_dataset()
