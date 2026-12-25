"""Tests for joyce.tokens: special token mapping and encode/decode.

Covers:
  - Fix #1: decode_stream works with fast tokenizer via _ID_TO_SEMANTIC fallback
  - Fix #13: regex auto-generated from CONTROL_SLOT_MAP (stays in sync)
  - Fix #19: no unnecessary global rebinding (module-level mutables work in-place)
  - General: encode/decode roundtrip, edge cases
"""

from __future__ import annotations

import re

import pytest
from transformers import AutoTokenizer

from joyce.tokens import (
    _ID_TO_SEMANTIC,
    _TOKEN_PATTERN,
    BANNED_TOKEN_IDS,
    BANNED_TOKENS,
    CONTROL_SLOT_MAP,
    TOKEN_MAP,
    decode_stream,
    encode_stream,
    setup_tokenizer,
)

MODEL = "Qwen/Qwen3.5-4B-Base"


@pytest.fixture(scope="module")
def tokenizer():
    """Load and setup the Qwen3 tokenizer once for all tests."""
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    setup_tokenizer(tok)
    return tok


class TestControlSlotResolution:
    """Verify that control token slots exist in Qwen3.5-4B-Base vocab."""

    def test_all_control_tokens_resolve(self, tokenizer):
        """Every entry in CONTROL_SLOT_MAP should resolve to a valid token ID."""
        vocab = tokenizer.get_vocab()
        for semantic, (control, _) in CONTROL_SLOT_MAP.items():
            assert control in vocab, f"{control} (for {semantic}) not in vocab"

    def test_token_ids_are_distinct(self, tokenizer):
        """All 8 special tokens map to distinct IDs."""
        assert len(set(TOKEN_MAP.values())) == len(CONTROL_SLOT_MAP)

    def test_banned_ids_populated(self, tokenizer):
        """BANNED_TOKEN_IDS populated with correct count after setup."""
        assert len(BANNED_TOKEN_IDS) == len(BANNED_TOKENS)
        for name in BANNED_TOKENS:
            assert TOKEN_MAP[name] in BANNED_TOKEN_IDS

    def test_banned_ids_no_duplicates(self, tokenizer):
        """BANNED_TOKEN_IDS should contain no duplicates after setup."""
        assert len(BANNED_TOKEN_IDS) == len(set(BANNED_TOKEN_IDS))

    def test_only_injected_tokens_banned(self, tokenizer):
        """Only harness-injected tokens should be banned."""
        assert set(BANNED_TOKENS) == {
            "<user>", "</user>", "<tool_response>", "</tool_response>",
            "<tools>", "</tools>",
        }

    def test_model_generated_tokens_not_banned(self, tokenizer):
        """Model-generated tokens should NOT be banned."""
        for token in ("<say>", "</say>", "<tool_call>", "</tool_call>"):
            assert TOKEN_MAP[token] not in BANNED_TOKEN_IDS, f"{token} should not be banned"


class TestRegexSyncWithMap:
    """Fix #13: regex is auto-generated from CONTROL_SLOT_MAP keys."""

    def test_regex_matches_all_semantic_tokens(self):
        """Regex should match every key in CONTROL_SLOT_MAP."""
        for token in CONTROL_SLOT_MAP:
            assert _TOKEN_PATTERN.search(token), f"Regex doesn't match {token!r}"

    def test_regex_does_not_match_partial(self):
        """Regex should not match partial or similar strings."""
        for partial in ["<user", "user>", "<users>", "<saying>"]:
            assert not _TOKEN_PATTERN.fullmatch(partial), f"Regex wrongly matches {partial!r}"

    def test_regex_generated_from_map(self):
        """The pattern should contain an entry for every CONTROL_SLOT_MAP key."""
        pattern_str = _TOKEN_PATTERN.pattern
        for token in CONTROL_SLOT_MAP:
            escaped = re.escape(token)
            assert escaped in pattern_str or token in pattern_str


class TestEncodeStream:
    def test_empty_string(self, tokenizer):
        assert encode_stream("", tokenizer) == []

    def test_single_tag(self, tokenizer):
        ids = encode_stream("<user>", tokenizer)
        assert ids == [TOKEN_MAP["<user>"]]

    def test_consecutive_tags(self, tokenizer):
        ids = encode_stream("<say></say>", tokenizer)
        assert ids == [TOKEN_MAP["<say>"], TOKEN_MAP["</say>"]]

    def test_tag_at_start(self, tokenizer):
        ids = encode_stream("<user>hello", tokenizer)
        assert ids[0] == TOKEN_MAP["<user>"]
        assert len(ids) > 1

    def test_tag_at_end(self, tokenizer):
        ids = encode_stream("hello</say>", tokenizer)
        assert ids[-1] == TOKEN_MAP["</say>"]

    def test_plain_text_no_tags(self, tokenizer):
        ids = encode_stream("hello world", tokenizer)
        special_ids = set(TOKEN_MAP.values())
        assert not any(i in special_ids for i in ids)

    def test_full_stream_example(self, tokenizer):
        text = "thinking\n<user>hello</user>\nmore thinking\n<say>hi</say>"
        ids = encode_stream(text, tokenizer)
        special_ids = set(TOKEN_MAP.values())
        found_specials = [i for i in ids if i in special_ids]
        assert len(found_specials) == 4  # user, /user, say, /say

    def test_raises_without_setup(self, tokenizer):
        """encode_stream requires setup_tokenizer to have been called."""
        from unittest.mock import patch

        with patch.dict("joyce.tokens.TOKEN_MAP", {}, clear=True), \
                pytest.raises(RuntimeError, match="setup_tokenizer"):
            encode_stream("<user>hello</user>", tokenizer)

    def test_decode_raises_without_setup(self, tokenizer):
        """decode_stream requires setup_tokenizer to have been called."""
        from unittest.mock import patch

        with patch.dict("joyce.tokens._ID_TO_SEMANTIC", {}, clear=True), \
                pytest.raises(RuntimeError, match="setup_tokenizer"):
            decode_stream([1, 2, 3], tokenizer)


class TestSetupIdempotency:
    """setup_tokenizer should be idempotent, safe to call multiple times."""

    def test_double_setup_returns_same_map(self, tokenizer):
        """Calling setup_tokenizer twice returns the same token map."""
        result = setup_tokenizer(tokenizer)
        assert result == dict(TOKEN_MAP)
        result2 = setup_tokenizer(tokenizer)
        assert result2 == result


class TestDecodeStream:
    """Fix #1: decode_stream works reliably with fast tokenizer."""

    def test_roundtrip_with_tags(self, tokenizer):
        """Encode then decode should preserve semantic tag names."""
        original = "<user>hello</user>\n<say>world</say>"
        ids = encode_stream(original, tokenizer)
        decoded = decode_stream(ids, tokenizer)
        for tag in ["<user>", "</user>", "<say>", "</say>"]:
            assert tag in decoded, f"{tag} not found in decoded output"

    def test_id_to_semantic_populated(self, tokenizer):
        """_ID_TO_SEMANTIC should be populated after setup."""
        assert len(_ID_TO_SEMANTIC) == len(CONTROL_SLOT_MAP)
        for semantic, tid in TOKEN_MAP.items():
            assert _ID_TO_SEMANTIC[tid] == semantic

    def test_id_to_semantic_bidirectional(self, tokenizer):
        """Every TOKEN_MAP value should have a reverse entry, and vice versa."""
        assert set(_ID_TO_SEMANTIC.keys()) == set(TOKEN_MAP.values())
        assert set(_ID_TO_SEMANTIC.values()) == set(TOKEN_MAP.keys())

    def test_decode_special_token_by_id(self, tokenizer):
        """Decoding a single special token ID should give the semantic name."""
        decoded = decode_stream([TOKEN_MAP["<say>"]], tokenizer)
        assert "<say>" in decoded

    def test_decode_mixed_tokens(self, tokenizer):
        """Mix of regular and special tokens decodes correctly."""
        text_ids = tokenizer.encode("hello", add_special_tokens=False)
        ids = [TOKEN_MAP["<say>"]] + text_ids + [TOKEN_MAP["</say>"]]
        decoded = decode_stream(ids, tokenizer)
        assert "<say>" in decoded
        assert "hello" in decoded
        assert "</say>" in decoded

    def test_decode_empty(self, tokenizer):
        assert decode_stream([], tokenizer) == ""
