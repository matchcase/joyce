"""Check Qwen 3.5 4B Base tokenizer against our token mappings."""

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B-Base")
if hasattr(tok, "tokenizer"):
    tok = tok.tokenizer
vocab = tok.get_vocab()

# Our mappings from tokens.py
our_tokens = {
    "<user>": "<|object_ref_start|>",
    "</user>": "<|object_ref_end|>",
    "<say>": "<|box_start|>",
    "</say>": "<|box_end|>",
    "<tool_call>": "<tool_call>",
    "</tool_call>": "</tool_call>",
    "<tool_response>": "<tool_response>",
    "</tool_response>": "</tool_response>",
    "<tools>": "<|quad_start|>",
    "</tools>": "<|quad_end|>",
}

print("=== Checking our token mappings against actual vocab ===\n")
for semantic, control in our_tokens.items():
    if control in vocab:
        tid = vocab[control]
        print(f"  OK  {semantic:20s} -> {control:25s}  ID={tid}")
    else:
        print(f"  MISS  {semantic:20s} -> {control:25s}  NOT IN VOCAB")

print()
print(f"Vocab size: {len(vocab)}")
print(f"EOS token: {repr(tok.eos_token)} (ID={tok.eos_token_id})")
print(f"BOS token: {repr(tok.bos_token)} (ID={tok.bos_token_id})")
print(f"PAD token: {repr(tok.pad_token)} (ID={tok.pad_token_id})")

# Show all special tokens
print("\n=== All special/added tokens ===\n")
special = tok.all_special_tokens
special_ids = tok.all_special_ids
for name, tid in sorted(zip(special, special_ids, strict=True), key=lambda x: x[1]):
    print(f"  {tid:6d}  {name}")

# Show control tokens in the 248000-248100 range (where our tokens live)
print("\n=== Control tokens in ID range 248000-248100 ===\n")
id_to_token = {v: k for k, v in vocab.items()}
for tid in range(248000, 248100):
    if tid in id_to_token:
        name = id_to_token[tid]
        marker = " <-- OURS" if name in our_tokens.values() else ""
        print(f"  {tid:6d}  {name}{marker}")

# Verify IDs match what our docstring says
print("\n=== Verifying docstring IDs ===\n")
expected = {
    "<|object_ref_start|>": 248047,
    "<|object_ref_end|>": 248048,
    "<|box_start|>": 248049,
    "<|box_end|>": 248050,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
    "<|quad_start|>": 248051,
    "<|quad_end|>": 248052,
}
for token, expected_id in expected.items():
    actual_id = vocab.get(token)
    status = "OK" if actual_id == expected_id else f"MISMATCH (got {actual_id})"
    print(f"  {status:12s}  {token:25s}  expected={expected_id}  actual={actual_id}")
