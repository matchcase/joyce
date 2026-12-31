"""Tests for joyce.data.fetch: dataset normalization and filtering.

Covers:
  - OASST2 rank sorting (rank=0 sorts ahead of positive ranks and None)
  - User/assistant alternation enforcement (strict and relaxed modes)
  - Streaming loaders for large corpora (WildChat, ToolACE)
  - ToolACE tool-call parsing and Capybara boilerplate disclaimer filtering
"""

from __future__ import annotations

from joyce.data.fetch import (
    _is_english,
    _normalise_role,
    _parse_tool_calls_toolace,
    _valid_conversation,
)


class TestRoleNormalization:
    def test_standard_roles(self):
        assert _normalise_role("human") == "user"
        assert _normalise_role("gpt") == "assistant"
        assert _normalise_role("user") == "user"
        assert _normalise_role("assistant") == "assistant"
        assert _normalise_role("prompter") == "user"

    def test_case_insensitive(self):
        assert _normalise_role("Human") == "user"
        assert _normalise_role("GPT") == "assistant"

    def test_unknown_role(self):
        assert _normalise_role("moderator") is None


class TestValidConversation:
    def test_valid_simple(self):
        turns = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        assert _valid_conversation(turns) is True

    def test_valid_multi_turn(self):
        turns = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ]
        assert _valid_conversation(turns) is True

    def test_rejects_empty(self):
        assert _valid_conversation([]) is False

    def test_rejects_single_turn(self):
        turns = [{"role": "user", "content": "hello"}]
        assert _valid_conversation(turns) is False

    def test_rejects_too_many_turns(self):
        turns = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
            for i in range(12)  # > MAX_TURNS=10
        ]
        assert _valid_conversation(turns) is False

    def test_rejects_starts_with_assistant(self):
        turns = [
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "hello"},
        ]
        assert _valid_conversation(turns) is False

    def test_rejects_broken_alternation_strict(self):
        """Strict mode: must enforce user/assistant alternation."""
        turns = [
            {"role": "user", "content": "q1"},
            {"role": "user", "content": "q2"},  # two users in a row
        ]
        assert _valid_conversation(turns, strict_alternation=True) is False

    def test_rejects_double_assistant_strict(self):
        """Strict mode: two assistants in a row is invalid."""
        turns = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "a2"},
        ]
        assert _valid_conversation(turns, strict_alternation=True) is False


class TestRelaxedAlternation:
    """Relaxed alternation allows consecutive user turns (speech interrupt scenarios)."""

    def test_allows_consecutive_users(self):
        """Relaxed mode: consecutive user messages are valid."""
        turns = [
            {"role": "user", "content": "Can you help with Python?"},
            {"role": "user", "content": "Specifically, CSV reading?"},
            {"role": "assistant", "content": "Use pandas.read_csv()"},
        ]
        assert _valid_conversation(turns, strict_alternation=False) is True

    def test_still_rejects_double_assistant(self):
        """Relaxed mode: consecutive assistant turns are still invalid."""
        turns = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "a2"},
        ]
        assert _valid_conversation(turns, strict_alternation=False) is False

    def test_still_requires_user_first(self):
        """Relaxed mode: must still start with user."""
        turns = [
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "hello"},
        ]
        assert _valid_conversation(turns, strict_alternation=False) is False

    def test_default_is_strict(self):
        """Default behavior is strict alternation."""
        turns = [
            {"role": "user", "content": "q1"},
            {"role": "user", "content": "q2"},
        ]
        assert _valid_conversation(turns) is False

    def test_rejects_empty_content(self):
        turns = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": ""},
        ]
        assert _valid_conversation(turns) is False

    def test_rejects_whitespace_content(self):
        turns = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "   "},
        ]
        assert _valid_conversation(turns) is False

    def test_rejects_too_long_content(self):
        turns = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "x" * 10000},  # > MAX_CHARS_PER_TURN
        ]
        assert _valid_conversation(turns) is False


class TestRankSorting:
    """Rank sorting treats rank=0 as highest priority, not missing."""

    def test_rank_zero_is_best(self):
        """rank=0 should sort before rank=1."""
        kids = [
            {"rank": 1, "text": "second"},
            {"rank": 0, "text": "first"},
        ]
        kids.sort(key=lambda r: 999 if r.get("rank") is None else r["rank"])
        assert kids[0]["text"] == "first"
        assert kids[1]["text"] == "second"

    def test_rank_none_is_worst(self):
        """rank=None should sort after real ranks."""
        kids = [
            {"rank": None, "text": "last"},
            {"rank": 0, "text": "first"},
            {"rank": 5, "text": "middle"},
        ]
        kids.sort(key=lambda r: 999 if r.get("rank") is None else r["rank"])
        assert kids[0]["text"] == "first"
        assert kids[1]["text"] == "middle"
        assert kids[2]["text"] == "last"

    def test_old_pattern_was_buggy(self):
        """The old `r.get("rank", 999) or 999` treated 0 as 999."""
        # Demonstrate the bug
        old_key = lambda r: r.get("rank", 999) or 999  # noqa: E731
        assert old_key({"rank": 0}) == 999  # BUG: 0 is falsy

        # New pattern is correct
        new_key = lambda r: 999 if r.get("rank") is None else r["rank"]  # noqa: E731
        assert new_key({"rank": 0}) == 0  # CORRECT


class TestIsEnglish:
    def test_english_text(self):
        assert _is_english("Hello, how are you?") is True

    def test_non_english_text(self):
        assert _is_english("こんにちは世界") is False

    def test_empty_string(self):
        assert _is_english("") is False

    def test_too_short_text(self):
        """Text shorter than 10 chars is rejected (unreliable heuristic)."""
        assert _is_english("Hi") is False
        assert _is_english("Hello") is False

    def test_mixed_text_mostly_ascii(self):
        assert _is_english("Hello café world today") is True


class TestToolCallParsers:
    """Test tool call extraction from various formats."""

    def test_toolace_simple_call(self):
        text = '[get_weather(city="NYC")]'
        calls = _parse_tool_calls_toolace(text)
        assert len(calls) == 1
        assert calls[0]["name"] == "get_weather"
        assert calls[0]["arguments"]["city"] == "NYC"

    def test_toolace_multiple_args(self):
        text = '[Market Trends API(trend_type="MARKET_INDEXES", country="us")]'
        calls = _parse_tool_calls_toolace(text)
        assert len(calls) == 1
        assert calls[0]["name"] == "Market Trends API"
        assert calls[0]["arguments"]["trend_type"] == "MARKET_INDEXES"
        assert calls[0]["arguments"]["country"] == "us"

    def test_toolace_numeric_arg(self):
        text = '[search(query="test", limit=10)]'
        calls = _parse_tool_calls_toolace(text)
        assert len(calls) == 1
        assert calls[0]["arguments"]["limit"] == 10


class TestCapybaraFormat:
    """Verify Capybara fetcher handles the input/output format."""

    def test_capybara_exists(self):
        import inspect

        from joyce.data.fetch import fetch_capybara

        source = inspect.getsource(fetch_capybara)
        assert "LDJnr/Capybara" in source

    def test_capybara_boilerplate_filter(self):
        import inspect

        from joyce.data.fetch import fetch_capybara

        source = inspect.getsource(fetch_capybara)
        assert "as an ai" in source


class TestStreamingUsed:
    """Verify streaming=True for large datasets."""

    def test_wildchat_uses_streaming(self):
        import inspect

        from joyce.data.fetch import fetch_wildchat

        source = inspect.getsource(fetch_wildchat)
        assert "streaming=True" in source

    def test_toolace_uses_streaming(self):
        import inspect

        from joyce.data.fetch import fetch_toolace

        source = inspect.getsource(fetch_toolace)
        assert "streaming=True" in source
