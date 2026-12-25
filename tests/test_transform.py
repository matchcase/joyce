"""Tests for joyce.data.transform: incremental DeepSeek transformation pipeline.

Covers:
  - _load_done_ids: crash recovery with exact _v0 suffix stripping
  - _extract_and_convert: <response> → <say> conversion
  - _prebuild_turn: pre-building token blocks for a turn group
  - _prebuild_stream: full conversation pre-build + validation
  - _truncate_afterthought: random truncation of final afterthought
  - _apply_speech_interrupts: programmatic speech truncation
  - _get_turn_groups: turn grouping with tool-use support
  - _dedup_stream: cross-boundary deduplication
  - Client cleanup: verify finally block
  - Async iteration: verify regular for-loop
"""

from __future__ import annotations

import json
from pathlib import Path

from joyce.data.transform import (
    _apply_speech_interrupts,
    _clean_stream,
    _dedup_stream,
    _extract_and_convert,
    _format_tool_call,
    _get_turn_groups,
    _load_done_ids,
    _prebuild_stream,
    _prebuild_turn,
    _truncate_afterthought,
)


class TestExtractAndConvert:
    def test_converts_response_to_say(self):
        text = "thinking<response>hello world</response>afterthought"
        converted, ok = _extract_and_convert(text)
        assert ok is True
        assert "<say>hello world</say>" in converted
        assert "<response>" not in converted

    def test_no_response_tag(self):
        text = "just thinking with no response"
        converted, ok = _extract_and_convert(text)
        assert ok is False
        assert converted == text

    def test_multiple_response_tags(self):
        text = "think<response>a</response>more<response>b</response>"
        converted, ok = _extract_and_convert(text)
        assert ok is True
        assert "<say>a</say>" in converted
        assert "<say>b</say>" in converted

    def test_accepts_raw_say_tags(self):
        text = "thinking<say>hello world</say>afterthought"
        converted, ok = _extract_and_convert(text)
        assert ok is True
        assert "<say>hello world</say>" in converted


class TestPrebuildTurn:
    def test_simple_turn(self):
        group = {
            "user_msg": "hello",
            "asst_msg": "hi there",
            "tool_calls": None,
            "tool_responses": None,
        }
        result = _prebuild_turn(group)
        assert result is not None
        prefix, say_target = result
        assert prefix == "<user>hello</user>[FILL]"
        assert say_target == "hi there"

    def test_tool_use_turn(self):
        group = {
            "user_msg": "What's the weather?",
            "asst_msg": "It's sunny.",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "NYC"}}],
            "tool_responses": [{"content": '{"temp": 72}', "tool_name": "get_weather"}],
        }
        result = _prebuild_turn(group)
        assert result is not None
        prefix, say_target = result
        assert "<user>What's the weather?</user>" in prefix
        assert "<tool_call>" in prefix
        assert "<tool_response>" in prefix
        assert prefix.count("[FILL]") == 3
        assert say_target == "It's sunny."


class TestPrebuildStream:
    def test_simple_conversation(self):
        convo = {
            "id": "test_1",
            "turns": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ],
        }
        result = _prebuild_stream(convo)
        assert result is not None
        assert len(result) == 1
        assert result[0]["has_tools"] is False

    def test_tool_use_conversation(self):
        convo = {
            "id": "test_2",
            "turns": [
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"name": "wx", "arguments": {}}]},
                {"role": "tool", "content": "sunny", "tool_name": "wx"},
                {"role": "assistant", "content": "It's sunny."},
            ],
        }
        result = _prebuild_stream(convo)
        assert result is not None
        assert len(result) == 1
        assert result[0]["has_tools"] is True

    def test_rejects_short_tool_response(self):
        """Tool-use turns with very short assistant response are rejected."""
        convo = {
            "id": "test_3",
            "turns": [
                {"role": "user", "content": "Do it"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"name": "api", "arguments": {}}]},
                {"role": "tool", "content": "ok", "tool_name": "api"},
                {"role": "assistant", "content": "ok"},  # too short (<5 chars stripped)
            ],
        }
        result = _prebuild_stream(convo)
        assert result is None

    def test_rejects_empty_turns(self):
        convo = {"id": "test_4", "turns": []}
        assert _prebuild_stream(convo) is None


class TestDedupStream:
    def test_removes_consecutive_repeat(self):
        text = (
            "that should clarify the boundary i can talk about computation "
            "but not do it that should clarify the boundary i can talk about "
            "computation but not do it"
        )
        result = _dedup_stream(text)
        assert "clarify the boundary" in result
        # Second occurrence should be stripped
        idx1 = result.find("clarify the boundary")
        idx2 = result.find("clarify the boundary", idx1 + 1)
        assert idx2 == -1

    def test_keeps_unique_text(self):
        text = (
            "this is completely unique text with no repetition "
            "and another unique sentence that stands on its own"
        )
        assert _dedup_stream(text) == text

    def test_short_text_unchanged(self):
        text = "hello world"
        assert _dedup_stream(text) == text

    def test_preserves_tags(self):
        text = (
            "<say>response</say> thinking about things "
            "<user>question</user> more unique thinking"
        )
        result = _dedup_stream(text)
        assert "<say>" in result
        assert "</say>" in result
        assert "<user>" in result

    def test_non_adjacent_duplicate(self):
        phrase = ("the best approach is to use recursive algorithms"
                  " with memoization for optimal performance")
        text = (
            f"thinking {phrase} definitely "
            "<say>Use recursion.</say> afterthought "
            f"<user>q2</user> {phrase} again more thinking"
        )
        result = _dedup_stream(text)
        # First occurrence kept
        assert "recursive algorithms" in result
        # Should not appear twice
        first = result.find("recursive algorithms")
        second = result.find("recursive algorithms", first + 1)
        assert second == -1


class TestCleanStream:
    def test_strips_newlines(self):
        assert _clean_stream("hello\nworld") == "hello world"

    def test_collapses_spaces(self):
        assert _clean_stream("hello   world") == "hello world"

    def test_strips_edges(self):
        assert _clean_stream("  hello  ") == "hello"


class TestTruncateAfterthought:
    def test_no_say_tag(self):
        text = "just thinking with no say"
        assert _truncate_afterthought(text) == text

    def test_preserves_say_content(self):
        """The <say>...</say> block should always be preserved."""
        import random
        random.seed(42)
        text = (
            "thinking<say>important response</say>"
            "afterthought words here that might get truncated"
        )
        result = _truncate_afterthought(text)
        assert "<say>important response</say>" in result

    def test_truncation_varies_with_seed(self):
        """Different random seeds should produce different truncation lengths."""
        import random
        text = "thinking<say>response</say>one two three four five six seven eight nine ten"
        results = set()
        for seed in range(20):
            random.seed(seed)
            results.add(_truncate_afterthought(text))
        assert len(results) > 1  # at least some variation

    def test_short_afterthought_no_crash(self):
        """Short afterthoughts (1-3 words) must not crash with randint ValueError."""
        import random
        for n_words in range(1, 4):
            tail = " ".join(f"w{i}" for i in range(n_words))
            text = f"thinking<say>response</say>{tail}"
            for seed in range(50):
                random.seed(seed)
                result = _truncate_afterthought(text)
                assert "<say>response</say>" in result


class TestApplySpeechInterrupts:
    def test_single_say_block_untouched(self):
        text = "thinking<say>only response</say>afterthought"
        result = _apply_speech_interrupts(text, rate=1.0)
        assert result == text  # single block never truncated

    def test_last_say_block_untouched(self):
        """The last <say> block should never be truncated."""
        import random
        random.seed(0)
        text = (
            "think<say>first response here with many words</say>"
            "more thinking<user>q2</user>think<say>last response</say>trail"
        )
        result = _apply_speech_interrupts(text, rate=1.0)
        assert "<say>last response</say>" in result

    def test_rate_zero_no_changes(self):
        text = (
            "think<say>first response</say>thought<user>q</user>"
            "think<say>second response</say>trail"
        )
        result = _apply_speech_interrupts(text, rate=0.0)
        assert result == text


class TestLoadDoneIds:
    def test_empty_file(self, tmp_path: Path):
        f = tmp_path / "out.jsonl"
        f.write_text("")
        assert _load_done_ids(f) == set()

    def test_nonexistent_file(self, tmp_path: Path):
        f = tmp_path / "nonexistent.jsonl"
        assert _load_done_ids(f) == set()

    def test_normal_ids(self, tmp_path: Path):
        f = tmp_path / "out.jsonl"
        f.write_text(
            json.dumps({"id": "sharegpt_123_v0", "text": "..."}) + "\n"
            + json.dumps({"id": "wildchat_456_v0", "text": "..."}) + "\n"
        )
        done = _load_done_ids(f)
        assert "sharegpt_123" in done
        assert "wildchat_456" in done

    def test_exact_v0_suffix_stripping(self, tmp_path: Path):
        f = tmp_path / "out.jsonl"
        f.write_text(json.dumps({"id": "oasst2_abcv1234_v0", "text": "..."}) + "\n")
        done = _load_done_ids(f)
        assert "oasst2_abcv1234" in done

    def test_corrupt_json_lines_skipped(self, tmp_path: Path):
        f = tmp_path / "out.jsonl"
        f.write_text(
            json.dumps({"id": "good_1_v0", "text": "ok"}) + "\n"
            + '{"id": "truncated_\n'
            + json.dumps({"id": "good_2_v0", "text": "ok"}) + "\n"
        )
        done = _load_done_ids(f)
        assert "good_1" in done
        assert "good_2" in done
        assert len(done) == 2

    def test_blank_lines_skipped(self, tmp_path: Path):
        f = tmp_path / "out.jsonl"
        f.write_text(
            json.dumps({"id": "test_1_v0", "text": "ok"}) + "\n"
            + "\n\n"
        )
        done = _load_done_ids(f)
        assert "test_1" in done
        assert len(done) == 1

    def test_missing_id_field_skipped(self, tmp_path: Path):
        f = tmp_path / "out.jsonl"
        f.write_text(
            json.dumps({"id": "good_1_v0", "text": "ok"}) + "\n"
            + json.dumps({"text": "no id here"}) + "\n"
            + json.dumps({"id": "good_2_v0", "text": "ok"}) + "\n"
        )
        done = _load_done_ids(f)
        assert "good_1" in done
        assert "good_2" in done
        assert len(done) == 2


class TestFormatToolCall:
    def test_simple_tool_call(self):
        call = {"name": "get_weather", "arguments": {"city": "NYC"}}
        result = _format_tool_call(call)
        assert "<tool_call>" in result
        assert "</tool_call>" in result
        assert "<function=get_weather>" in result
        assert "<parameter=city>NYC</parameter>" in result
        assert "</function>" in result

    def test_multiple_args(self):
        call = {"name": "search", "arguments": {"query": "test", "limit": 10}}
        result = _format_tool_call(call)
        assert "<parameter=query>test</parameter>" in result
        assert "<parameter=limit>10</parameter>" in result

    def test_no_args(self):
        call = {"name": "get_status", "arguments": {}}
        result = _format_tool_call(call)
        assert "<function=get_status>" in result
        assert "</function>" in result

    def test_single_line_format(self):
        call = {"name": "fn", "arguments": {"a": "b"}}
        result = _format_tool_call(call)
        assert "\n" not in result


class TestGetTurnGroups:
    def test_simple_conversation(self):
        convo = {
            "turns": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ]
        }
        groups = _get_turn_groups(convo)
        assert len(groups) == 1
        assert groups[0]["user_msg"] == "hello"
        assert groups[0]["asst_msg"] == "hi"
        assert groups[0]["tool_calls"] is None
        assert groups[0]["tool_responses"] is None

    def test_tool_use_conversation(self):
        tc = [{"name": "get_weather", "arguments": {"city": "NYC"}}]
        convo = {
            "turns": [
                {"role": "user", "content": "What's the weather?"},
                {"role": "assistant", "content": "", "tool_calls": tc},
                {"role": "tool", "content": '{"temp": 72}', "tool_name": "get_weather"},
                {"role": "assistant", "content": "It's 72 degrees."},
            ]
        }
        groups = _get_turn_groups(convo)
        assert len(groups) == 1
        assert groups[0]["user_msg"] == "What's the weather?"
        assert groups[0]["asst_msg"] == "It's 72 degrees."
        assert groups[0]["tool_calls"] is not None
        assert len(groups[0]["tool_calls"]) == 1
        assert groups[0]["tool_calls"][0]["name"] == "get_weather"
        assert groups[0]["tool_responses"] is not None
        assert len(groups[0]["tool_responses"]) == 1

    def test_mixed_conversation(self):
        """Regular turn followed by tool-use turn."""
        tc = [{"name": "weather", "arguments": {}}]
        convo = {
            "turns": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Check weather"},
                {"role": "assistant", "content": "", "tool_calls": tc},
                {"role": "tool", "content": "sunny", "tool_name": "weather"},
                {"role": "assistant", "content": "It's sunny."},
            ]
        }
        groups = _get_turn_groups(convo)
        assert len(groups) == 2
        assert groups[0]["tool_calls"] is None
        assert groups[1]["tool_calls"] is not None

    def test_empty_turns(self):
        convo = {"turns": []}
        assert _get_turn_groups(convo) == []

    def test_incomplete_tool_group_skipped(self):
        """Tool call with no final assistant response should be dropped."""
        tc = [{"name": "api", "arguments": {}}]
        convo = {
            "turns": [
                {"role": "user", "content": "Do something"},
                {"role": "assistant", "content": "", "tool_calls": tc},
            ]
        }
        groups = _get_turn_groups(convo)
        assert len(groups) == 0

    def test_tool_call_without_response_skipped(self):
        """Tool call with no tool response should be dropped."""
        tc = [{"name": "api", "arguments": {}}]
        convo = {
            "turns": [
                {"role": "user", "content": "Do something"},
                {"role": "assistant", "content": "", "tool_calls": tc},
                {"role": "assistant", "content": "Here's the answer."},
            ]
        }
        groups = _get_turn_groups(convo)
        # The tool_calls group is skipped because no tool response
        # The second assistant turn is not matched (no preceding user)
        assert len(groups) == 0


class TestResponseValidation:
    def test_transform_one_uses_check_tags(self):
        import inspect

        from joyce.data.transform import _transform_one_inner
        source = inspect.getsource(_transform_one_inner)
        assert "check_tags" in source


class TestClientCleanup:
    def test_transform_all_has_finally_close(self):
        import inspect

        from joyce.data.transform import transform_all
        source = inspect.getsource(transform_all)
        assert "finally:" in source
        assert "await client.close()" in source


class TestAsyncIteration:
    def test_uses_regular_for_loop(self):
        import inspect

        from joyce.data.transform import transform_all
        source = inspect.getsource(transform_all)
        # Drains an as_completed iterator inside tqdm; the variable name
        # is incidental, but the construct must be the synchronous for-loop.
        assert "tqdm(" in source
        assert "asyncio.as_completed(" in source
        assert "async for" not in source
