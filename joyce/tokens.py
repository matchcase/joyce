"""Special token definitions and tokenizer setup for Joyce stream format.

Qwen3.5-4B-Base has no <|extra_N|> slots (those were Qwen1-only). Instead we
repurpose vision/object-reference control tokens that exist in the tokenizer
but are unused by the text-only base model. Their embeddings already have
allocated rows in the embedding matrix, so no resize is needed.

Repurposed tokens (all unused in text-only Qwen3.5-4B-Base):
  <|object_ref_start|> (248047)  →  <user>
  <|object_ref_end|>   (248048)  →  </user>
  <|box_start|>        (248049)  →  <say>
  <|box_end|>          (248050)  →  </say>
  <|quad_start|>       (248051)  →  <tools>
  <|quad_end|>         (248052)  →  </tools>

Native tool-use special tokens (Qwen3.5-4B-Base IDs 248058-248067):
  <tool_call>      (248058)  →  model-generated
  </tool_call>     (248059)  →  model-generated
  <tool_response>  (248066)  →  harness-injected, loss-masked
  </tool_response> (248067)  →  harness-injected, loss-masked

The model thinks continuously. Generation only stops when user input arrives
(harness injects <user>...</user>). If the model is mid-speech, the harness
forces </say> before injecting user input. The model generates <say>, </say>,
<tool_call>, and </tool_call>; the harness injects <user>, </user>,
<tool_response>, </tool_response>, <tools>, and </tools>.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = [
    "BANNED_TOKEN_IDS",
    "BANNED_TOKENS",
    "CONTROL_SLOT_MAP",
    "TOKEN_MAP",
    "decode_stream",
    "encode_stream",
    "setup_tokenizer",
]

# Maps our semantic token names → the Qwen3.5 control token strings we repurpose.
# The bool indicates whether the token is "model-generated" (True) or "harness-injected" (False).
# Injected tokens are logit-banned at inference and loss-masked during training.
CONTROL_SLOT_MAP: dict[str, tuple[str, bool]] = {
    "<user>": ("<|object_ref_start|>", False),
    "</user>": ("<|object_ref_end|>", False),
    "<say>": ("<|box_start|>", True),
    "</say>": ("<|box_end|>", True),
    "<tool_call>": ("<tool_call>", True),
    "</tool_call>": ("</tool_call>", True),
    "<tool_response>": ("<tool_response>", False),
    "</tool_response>": ("</tool_response>", False),
    "<tools>": ("<|quad_start|>", False),
    "</tools>": ("<|quad_end|>", False),
}

# Derived from CONTROL_SLOT_MAP: tokens the model must never generate
BANNED_TOKENS = [name for name, (_, gen) in CONTROL_SLOT_MAP.items() if not gen]

# Regex that matches any of our semantic token strings (auto-generated from map keys)
_TOKEN_PATTERN = re.compile("(" + "|".join(re.escape(t) for t in CONTROL_SLOT_MAP) + ")")


def _resolve_ids(tokenizer: PreTrainedTokenizerBase) -> dict[str, int]:
    """Resolve semantic token names to integer IDs via the tokenizer vocab."""
    token_map: dict[str, int] = {}
    vocab = tokenizer.get_vocab()
    missing = []
    for semantic, (control, _) in CONTROL_SLOT_MAP.items():
        if control not in vocab:
            missing.append(f"{control!r} (for {semantic!r})")
        else:
            token_map[semantic] = vocab[control]
    if missing:
        resolved = list(token_map.keys())
        raise ValueError(
            f"Control tokens not found in tokenizer vocab: {', '.join(missing)}. "
            f"Resolved so far: {resolved}. Expected Qwen3.5-4B-Base tokenizer."
        )
    return token_map


# Module-level cache, populated by setup_tokenizer()
TOKEN_MAP: dict[str, int] = {}
BANNED_TOKEN_IDS: list[int] = []

# Reverse lookup: token ID → semantic name. Used by decode_stream() as a
# reliable fallback that works with both fast and slow tokenizers.
_ID_TO_SEMANTIC: dict[int, str] = {}


def setup_tokenizer(tokenizer: PreTrainedTokenizerBase) -> dict[str, int]:
    """Register special tokens with the tokenizer and populate module-level maps.

    Call this once after loading the tokenizer.  It:
      1. Resolves control token strings → integer IDs
      2. Populates TOKEN_MAP, BANNED_TOKEN_IDS
      3. Updates decode mappings so tokenizer.decode() shows <user> etc.

    Idempotent: safe to call multiple times (re-patches each new tokenizer's
    decode mappings but only resolves IDs once).
    Returns the populated TOKEN_MAP for convenience.
    """
    # Resolve IDs once; skip on subsequent calls (same vocab → same IDs).
    if not TOKEN_MAP:
        token_map = _resolve_ids(tokenizer)
        id_to_sem = {v: k for k, v in token_map.items()}

        TOKEN_MAP.update(token_map)
        BANNED_TOKEN_IDS.clear()
        BANNED_TOKEN_IDS.extend(token_map[t] for t in BANNED_TOKENS)
        _ID_TO_SEMANTIC.update(id_to_sem)

    # Always patch the tokenizer's decode representation, even on repeat calls,
    # so each new tokenizer instance gets the semantic names.
    # Fast tokenizers (Rust backend) cannot be reliably patched; callers
    # must use decode_stream() instead of tokenizer.decode() for correct output.
    if hasattr(tokenizer, "_added_tokens_decoder"):
        from transformers.tokenization_utils_base import AddedToken

        for semantic, tid in TOKEN_MAP.items():
            tokenizer._added_tokens_decoder[tid] = AddedToken(
                semantic, special=True, normalized=False
            )
        if hasattr(tokenizer, "_update_trie"):
            tokenizer._update_trie()

    return dict(TOKEN_MAP)


def encode_stream(text: str, tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Tokenize a stream-format string, replacing semantic tokens with control IDs.

    Splits *text* on the special token boundaries, tokenizes the plain-text
    segments normally, and inserts the mapped control-token IDs in place of the
    semantic token strings.

    Requires setup_tokenizer() to have been called first.
    """
    if not TOKEN_MAP:
        raise RuntimeError("Call setup_tokenizer() before encode_stream().")

    parts = _TOKEN_PATTERN.split(text)
    ids: list[int] = []
    for part in parts:
        if part in TOKEN_MAP:
            ids.append(TOKEN_MAP[part])
        elif part:
            ids.extend(tokenizer.encode(part, add_special_tokens=False))
    return ids


def decode_stream(token_ids: list[int], tokenizer: PreTrainedTokenizerBase) -> str:
    """Decode token IDs back to a stream-format string.

    Uses _ID_TO_SEMANTIC for reliable decoding of special tokens regardless
    of whether the tokenizer is fast or slow.

    Requires setup_tokenizer() to have been called first.
    """
    if not _ID_TO_SEMANTIC:
        raise RuntimeError("Call setup_tokenizer() before decode_stream().")

    # Decode in chunks: special tokens via our map, the rest via the tokenizer.
    chunks: list[str] = []
    buf: list[int] = []
    for tid in token_ids:
        if tid in _ID_TO_SEMANTIC:
            if buf:
                chunks.append(tokenizer.decode(buf, skip_special_tokens=False))
                buf = []
            chunks.append(_ID_TO_SEMANTIC[tid])
        else:
            buf.append(tid)
    if buf:
        chunks.append(tokenizer.decode(buf, skip_special_tokens=False))
    return "".join(chunks)
