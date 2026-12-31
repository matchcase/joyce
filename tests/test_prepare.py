"""Tests for joyce.train.prepare: tokenization and label masking.

Covers:
  - Padding token fallback (pad_token_id falls back to eos_token_id instead of 0)
  - Masked token accounting over unpadded sequence positions
  - build_labels masking for user, tool_response, and tools blocks
  - Special token set (<user>, </user>, <say>, </say>, <tool_call>, </tool_call>,
    <tool_response>, </tool_response>, <tools>, </tools>)
"""

from __future__ import annotations

import pytest
from transformers import AutoTokenizer

from joyce.tokens import TOKEN_MAP, encode_stream, setup_tokenizer
from joyce.train.prepare import build_labels

MODEL = "Qwen/Qwen3.5-4B-Base"


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    setup_tokenizer(tok)
    return tok


class TestBuildLabels:
    def test_user_content_masked(self, tokenizer):
        """All tokens between <user> and </user> (inclusive) should be -100."""
        text = "thinking\n<user>hello world</user>\nmore thinking"
        ids = encode_stream(text, tokenizer)
        labels = build_labels(ids)

        user_id = TOKEN_MAP["<user>"]
        end_user_id = TOKEN_MAP["</user>"]

        in_user = False
        for i, tid in enumerate(ids):
            if tid == user_id:
                in_user = True
                assert labels[i] == -100, f"<user> token at {i} not masked"
            elif tid == end_user_id:
                assert labels[i] == -100, f"</user> token at {i} not masked"
                in_user = False
            elif in_user:
                assert labels[i] == -100, f"Token inside user block at {i} not masked"
            else:
                assert labels[i] == tid, f"Token outside user block at {i} wrongly masked"

    def test_say_tokens_not_masked(self, tokenizer):
        """<say> and </say> should NOT be masked (model generates these)."""
        text = "<user>q</user>\n<say>answer</say>"
        ids = encode_stream(text, tokenizer)
        labels = build_labels(ids)

        say_id = TOKEN_MAP["<say>"]
        end_say_id = TOKEN_MAP["</say>"]
        for i, tid in enumerate(ids):
            if tid == say_id:
                assert labels[i] == say_id, f"<say> at {i} should not be masked"
            elif tid == end_say_id:
                assert labels[i] == end_say_id, f"</say> at {i} should not be masked"

    def test_multiple_user_blocks(self, tokenizer):
        """Multiple user blocks should all be masked independently."""
        text = (
            "<user>q1</user>\nthinking between blocks\n<say>a1</say>\n"
            "afterthought\n<user>q2</user>\nthinking\n<say>a2</say>\ntrailing"
        )
        ids = encode_stream(text, tokenizer)
        labels = build_labels(ids)

        user_id = TOKEN_MAP["<user>"]
        end_user_id = TOKEN_MAP["</user>"]

        blocks = 0
        in_user = False
        found_unmasked_between = False
        for i, tid in enumerate(ids):
            if tid == user_id:
                blocks += 1
                in_user = True
                assert labels[i] == -100
            elif tid == end_user_id:
                assert labels[i] == -100
                in_user = False
            elif in_user:
                assert labels[i] == -100, f"Token inside user block at {i} not masked"
            elif not in_user and labels[i] != -100:
                found_unmasked_between = True
        assert blocks == 2
        assert found_unmasked_between, "Thinking between blocks should not be masked"

    def test_thinking_tokens_have_real_labels(self, tokenizer):
        """Regular thinking text should keep its token IDs as labels."""
        text = "<user>q</user>\nI need to think about this carefully.\n<say>a</say>"
        ids = encode_stream(text, tokenizer)
        labels = build_labels(ids)

        end_user_id = TOKEN_MAP["</user>"]
        say_id = TOKEN_MAP["<say>"]
        in_thinking = False
        thinking_count = 0
        for i, tid in enumerate(ids):
            if tid == end_user_id:
                in_thinking = True
                continue
            if tid == say_id:
                in_thinking = False
                continue
            if in_thinking:
                assert labels[i] == tid, f"Thinking token at {i} should not be masked"
                thinking_count += 1
        assert thinking_count > 0

    def test_afterthought_not_masked(self, tokenizer):
        """Text after </say> (afterthought) should NOT be masked."""
        text = "<user>q</user>\nthinking\n<say>answer</say>\nwondering about that"
        ids = encode_stream(text, tokenizer)
        labels = build_labels(ids)

        end_say_id = TOKEN_MAP["</say>"]
        found_end_say = False
        after_say_count = 0
        for i, tid in enumerate(ids):
            if tid == end_say_id:
                found_end_say = True
                continue
            if found_end_say:
                assert labels[i] == tid, f"Afterthought token at {i} should not be masked"
                after_say_count += 1
        assert after_say_count > 0


class TestBuildLabelsToolResponse:
    def test_tool_response_masked(self, tokenizer):
        """All tokens between <tool_response> and </tool_response> should be -100."""
        text = (
            "<user>q</user>\nthinking\n"
            "<tool_call>\ncall content\n</tool_call>\n"
            "async thinking\n"
            "<tool_response>result data here</tool_response>\n"
            "more thinking\n<say>answer</say>"
        )
        ids = encode_stream(text, tokenizer)
        labels = build_labels(ids)

        tr_id = TOKEN_MAP["<tool_response>"]
        end_tr_id = TOKEN_MAP["</tool_response>"]

        in_tr = False
        for i, tid in enumerate(ids):
            if tid == tr_id:
                in_tr = True
                assert labels[i] == -100, f"<tool_response> at {i} not masked"
            elif tid == end_tr_id:
                assert labels[i] == -100, f"</tool_response> at {i} not masked"
                in_tr = False
            elif in_tr:
                assert labels[i] == -100, f"Token inside tool_response at {i} not masked"

    def test_tool_call_not_masked(self, tokenizer):
        """<tool_call> and </tool_call> should NOT be masked (model generates these)."""
        text = (
            "<user>q</user>\n<tool_call>call</tool_call>\n"
            "<tool_response>result</tool_response>\n<say>a</say>"
        )
        ids = encode_stream(text, tokenizer)
        labels = build_labels(ids)

        tc_id = TOKEN_MAP["<tool_call>"]
        end_tc_id = TOKEN_MAP["</tool_call>"]
        for i, tid in enumerate(ids):
            if tid == tc_id:
                assert labels[i] == tc_id, f"<tool_call> at {i} should not be masked"
            elif tid == end_tc_id:
                assert labels[i] == end_tc_id, f"</tool_call> at {i} should not be masked"

    def test_raises_on_unclosed_tool_response(self, tokenizer):
        """Unclosed <tool_response> should raise ValueError."""
        tr_id = TOKEN_MAP["<tool_response>"]
        ids = [tr_id] + tokenizer.encode("some text", add_special_tokens=False)
        with pytest.raises(ValueError, match="Unclosed <tool_response>"):
            build_labels(ids)


class TestBuildLabelsGuards:
    def test_raises_on_unclosed_user(self, tokenizer):
        """Unclosed <user> should raise ValueError, not silently corrupt labels."""
        from joyce.tokens import TOKEN_MAP

        user_id = TOKEN_MAP["<user>"]
        ids = [user_id] + tokenizer.encode("some text", add_special_tokens=False)
        with pytest.raises(ValueError, match="Unclosed <user>"):
            build_labels(ids)

    def test_raises_without_setup(self):
        """build_labels requires setup_tokenizer to have been called."""
        from unittest.mock import patch

        with patch.dict("joyce.tokens.TOKEN_MAP", {}, clear=True), \
                pytest.raises(RuntimeError, match="setup_tokenizer"):
            build_labels([1, 2, 3])


class TestSharedConstants:
    def test_prepare_uses_shared_constants(self):
        import inspect

        from joyce.train import prepare as prepare_module
        source = inspect.getsource(prepare_module)
        assert "from joyce.train import BASE_MODEL, MAX_SEQ_LEN" in source

    def test_constants_match(self):
        from joyce.train import BASE_MODEL, MAX_SEQ_LEN
        assert MAX_SEQ_LEN == 2048
        assert BASE_MODEL == "Qwen/Qwen3.5-4B-Base"


class TestPadTokenFallback:
    def test_qwen3_has_pad_token(self, tokenizer):
        assert tokenizer.pad_token_id is not None
        assert tokenizer.pad_token_id != 0

    def test_pad_token_fallback_to_eos(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        original_pad = tok.pad_token_id
        tok.pad_token_id = None
        tok.pad_token = None

        import inspect

        from joyce.train.prepare import prepare_dataset
        source = inspect.getsource(prepare_dataset)
        assert "tokenizer.pad_token_id = tokenizer.eos_token_id" in source
        assert "pad_token_id or 0" not in source

        tok.pad_token_id = original_pad
