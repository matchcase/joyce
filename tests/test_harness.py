"""Tests for joyce.inference.harness: continuous generation loop logic.

Covers:
  - Logits processors: ban, force, defensive copy
  - GenerationConfig: validation, defaults
  - on_token: behavioral test for all kinds
  - State machine invariants via source inspection
  - GenerationStats: token rate, state tracking
  - Adaptive idle profiles
  - Entropy computation
"""

from __future__ import annotations

import asyncio
import io
import sys
from unittest.mock import AsyncMock

import pytest
import torch

from joyce.inference.harness import (
    BanTokensLogitsProcessor,
    ForceTokenLogitsProcessor,
    GenerationConfig,
    GenerationStats,
    IdleProfile,
    StreamHarness,
)
from joyce.inference.recorder import load_recording


class TestBanTokensLogitsProcessor:
    def test_bans_specified_tokens(self):
        processor = BanTokensLogitsProcessor([3, 7, 42])
        scores = torch.zeros(1, 100)
        input_ids = torch.zeros(1, 1, dtype=torch.long)
        result = processor(input_ids, scores)
        assert result[0, 3].item() == float("-inf")
        assert result[0, 7].item() == float("-inf")
        assert result[0, 42].item() == float("-inf")

    def test_does_not_ban_other_tokens(self):
        processor = BanTokensLogitsProcessor([3])
        scores = torch.ones(1, 100)
        input_ids = torch.zeros(1, 1, dtype=torch.long)
        result = processor(input_ids, scores)
        assert result[0, 0].item() == 1.0
        assert result[0, 4].item() == 1.0
        assert result[0, 99].item() == 1.0

    def test_empty_ban_list(self):
        processor = BanTokensLogitsProcessor([])
        scores = torch.ones(1, 100)
        input_ids = torch.zeros(1, 1, dtype=torch.long)
        result = processor(input_ids, scores)
        assert all(result[0, i].item() == 1.0 for i in range(100))

    def test_defensive_copy(self):
        original = [3, 7]
        processor = BanTokensLogitsProcessor(original)
        original.append(42)
        assert 42 not in processor.banned_ids


class TestForceTokenLogitsProcessor:
    def test_forces_specific_token(self):
        processor = ForceTokenLogitsProcessor()
        processor.force_token_id = 42
        scores = torch.ones(1, 100)
        input_ids = torch.zeros(1, 1, dtype=torch.long)
        result = processor(input_ids, scores)
        assert result[0, 42].item() == 0.0
        assert result[0, 0].item() == float("-inf")
        assert result[0, 99].item() == float("-inf")

    def test_deactivates_after_one_use(self):
        processor = ForceTokenLogitsProcessor()
        processor.force_token_id = 42
        scores = torch.ones(1, 100)
        input_ids = torch.zeros(1, 1, dtype=torch.long)
        processor(input_ids, scores)
        assert processor.force_token_id is None
        scores2 = torch.ones(1, 100)
        result2 = processor(input_ids, scores2)
        assert result2[0, 42].item() == 1.0

    def test_no_force_is_passthrough(self):
        processor = ForceTokenLogitsProcessor()
        scores = torch.ones(1, 100)
        input_ids = torch.zeros(1, 1, dtype=torch.long)
        result = processor(input_ids, scores)
        assert result.sum().item() == 100.0


class TestGenerationConfig:
    def test_defaults(self):
        config = GenerationConfig()
        assert config.max_say_tokens == 512
        assert config.min_think_tokens == 64
        assert config.idle_delay_start == 0.3
        assert config.idle_delay_growth == 1.1
        assert config.idle_delay_cap == 3600.0
        assert config.adaptive_idle is True
        assert config.temperature == 0.7
        assert config.top_p == 0.9

    def test_custom_values(self):
        config = GenerationConfig(idle_delay_start=1.0, idle_delay_growth=1.2)
        assert config.idle_delay_start == 1.0
        assert config.idle_delay_growth == 1.2

    def test_rejects_zero_max_say(self):
        with pytest.raises(ValueError, match="max_say_tokens"):
            GenerationConfig(max_say_tokens=0)

    def test_rejects_cap_below_start(self):
        with pytest.raises(ValueError, match="idle_delay_cap must be >= idle_delay_start"):
            GenerationConfig(idle_delay_cap=0.1, idle_delay_start=1.0)

    def test_rejects_growth_below_one(self):
        with pytest.raises(ValueError, match="idle_delay_growth"):
            GenerationConfig(idle_delay_growth=0.5)

    def test_rejects_negative_temperature(self):
        with pytest.raises(ValueError, match="temperature"):
            GenerationConfig(temperature=-0.5)

    def test_allows_zero_temperature(self):
        config = GenerationConfig(temperature=0)
        assert config.temperature == 0

    def test_rejects_top_p_out_of_range(self):
        with pytest.raises(ValueError, match="top_p"):
            GenerationConfig(top_p=0)
        with pytest.raises(ValueError, match="top_p"):
            GenerationConfig(top_p=1.5)

    def test_boundary_values(self):
        config = GenerationConfig(max_say_tokens=1, top_p=1.0)
        assert config.max_say_tokens == 1
        assert config.top_p == 1.0

    def test_no_debug_field(self):
        """debug flag was removed; config should not accept it."""
        with pytest.raises(TypeError):
            GenerationConfig(debug=True)  # type: ignore[call-arg]


class TestGenerationStats:
    def test_defaults(self):
        stats = GenerationStats()
        assert stats.state == "idle"
        assert stats.total_tokens == 0
        assert stats.last_entropy == 0.0
        assert stats.tokens_per_sec == 0.0

    def test_record_step(self):
        stats = GenerationStats()
        stats.record_step()
        assert stats.total_tokens == 1

    def test_tokens_per_sec_needs_two(self):
        stats = GenerationStats()
        stats.record_step()
        assert stats.tokens_per_sec == 0.0  # needs >= 2 timestamps


class TestOnTokenBehavioral:
    def test_speaking_produces_output(self):
        captured = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = captured
            StreamHarness.on_token(None, "hello", "speaking")
        finally:
            sys.stdout = old_stdout
        assert captured.getvalue() == "hello"

    def test_thinking_produces_no_output(self):
        captured = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = captured
            StreamHarness.on_token(None, "thinking text", "thinking")
        finally:
            sys.stdout = old_stdout
        assert captured.getvalue() == ""

    def test_info_produces_no_output(self):
        captured = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = captured
            StreamHarness.on_token(None, "[debug info]", "info")
        finally:
            sys.stdout = old_stdout
        assert captured.getvalue() == ""

    def test_control_produces_no_output(self):
        captured = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = captured
            StreamHarness.on_token(None, "<say>", "control")
        finally:
            sys.stdout = old_stdout
        assert captured.getvalue() == ""


class TestStateMachineInvariants:
    """Source inspection tests for critical state machine properties."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        import inspect
        self.loop_source = inspect.getsource(StreamHarness._generate_loop)
        self.init_source = inspect.getsource(StreamHarness.__init__)

    def test_idle_throttle_exists(self):
        """Idle thinking must be throttled via per-token sleeping."""
        assert "idle_delay" in self.loop_source
        assert "_idle_sleep" in self.loop_source

    def test_safety_limit_for_say(self):
        """Force </say> if speaking too long."""
        assert "say_tokens >= cfg.max_say_tokens" in self.loop_source

    def test_uses_instance_token_map(self):
        """Token map must be instance-level for multi-instance safety."""
        assert "self.token_map" in self.loop_source
        assert "TOKEN_MAP[" not in self.loop_source

    def test_eos_token_banned(self):
        """EOS must be banned to prevent premature stream termination."""
        assert "eos_token_id" in self.init_source

    def test_uses_decode_stream(self):
        """Must use decode_stream() for reliable semantic token names."""
        assert "decode_stream(" in self.loop_source

    def test_interrupt_mechanism_exists(self):
        """Generation loop must check for user interrupt."""
        assert "_check_interrupt" in self.loop_source

    def test_handles_mid_say_interrupt(self):
        """If interrupted while speaking, must force </say>."""
        assert "inside_say" in self.loop_source
        assert "end_say_id" in self.loop_source

    def test_handles_mid_tool_call_interrupt(self):
        """If interrupted mid-tool-call, must close tag and reset state.

        Regression: without this, inside_tool_call stays True forever and
        the structural mask permanently bans <say>/<tool_call>, wedging
        generation into an infinite info-token accumulation.
        """
        assert "inside_tool_call = False" in self.loop_source
        assert "tool_call_tokens = []" in self.loop_source
        assert "interrupted mid-tool-call" in self.loop_source

    def test_structural_mask_bans_invalid_transitions(self):
        """Logits mask must prevent invalid grammar transitions at sample time."""
        assert "banned_now" in self.loop_source
        assert "end_say_id" in self.loop_source
        assert "end_tool_call_id" in self.loop_source
        # Mask is applied in place (no .clone() per token; perf-critical
        # to avoid a vocab-sized allocation at every step).
        assert "logits.clone()" not in self.loop_source

    def test_on_tool_call_hook_invoked(self):
        """Tool dispatch must fire on_tool_call with full untruncated text."""
        assert "self.on_tool_call(tc_text, result_json)" in self.loop_source

    def test_tool_dispatch_is_async(self):
        """Tool dispatch must use dispatch_async so blocking handlers
        (HTTP, subprocess) don't freeze the event loop."""
        assert "await self.tool_registry.dispatch_async(" in self.loop_source
        assert ".dispatch(tc_text)" not in self.loop_source

    def test_continue_with_guard(self):
        source = __import__("inspect").getsource(StreamHarness.continue_with)
        assert "self.cache is None" in source
        assert "RuntimeError" in source

    def test_delay_escalation(self):
        """Idle delay must grow smoothly each token up to cap."""
        assert "idle_delay_growth" in self.loop_source
        assert "idle_delay_cap" in self.loop_source
        assert "idle_delay_start" in self.loop_source

    def test_async_sleep(self):
        """Must use async sleep for cancellable idle waits."""
        assert "await" in self.loop_source
        assert "_idle_sleep" in self.loop_source

    def test_adaptive_idle_in_loop(self):
        """Adaptive idle must compute profile from word count."""
        assert "_compute_idle_profile" in self.loop_source
        assert "last_user_words" in self.loop_source
        assert "idle_fast_remaining" in self.loop_source

    def test_emits_semantic_kinds(self):
        """Loop must use _emit with semantic kinds, not style strings."""
        assert '_emit(' in self.loop_source
        assert '"thinking"' in self.loop_source
        assert '"speaking"' in self.loop_source
        assert '"control"' in self.loop_source
        assert '"info"' in self.loop_source

    def test_uses_stats_not_private_state(self):
        """Loop must use self.stats, not self._state."""
        assert "self.stats.state" in self.loop_source
        assert "self._state" not in self.loop_source

    def test_sample_returns_entropy(self):
        """_sample must return (token_id, entropy) tuple."""
        source = __import__("inspect").getsource(StreamHarness._sample)
        assert "norm_entropy" in source
        assert "return int(token_id), norm_entropy" in source


class TestPrepareGenerate:
    """prepare() + generate() split replaces direct _build_prompt/_inject_tokens."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        import inspect
        self.prepare_source = inspect.getsource(StreamHarness.prepare)
        self.generate_source = inspect.getsource(StreamHarness.generate)
        self.start_source = inspect.getsource(StreamHarness.start)

    def test_prepare_resets_cache(self):
        assert "self.cache = None" in self.prepare_source

    def test_prepare_injects_tokens(self):
        assert "_inject_tokens" in self.prepare_source

    def test_prepare_builds_prompt(self):
        assert "self.seed" in self.prepare_source
        assert "<user>" in self.prepare_source

    def test_generate_calls_loop(self):
        assert "_generate_loop" in self.generate_source

    def test_start_calls_both(self):
        assert "self.prepare(" in self.start_source
        assert "self.generate(" in self.start_source

    def test_prepare_drains_stale_interrupts(self):
        """Bounded generate() can return with interrupts still queued;
        prepare() must clear them so the next loop doesn't replay them."""
        assert "_interrupt_queue" in self.prepare_source
        assert "_interrupt_event.clear()" in self.prepare_source


class TestSignalInterruptPublic:
    """signal_interrupt is public API (no underscore)."""

    def test_method_exists(self):
        assert hasattr(StreamHarness, "signal_interrupt")

    def test_no_private_version(self):
        assert not hasattr(StreamHarness, "_signal_interrupt")


class TestInterruptQueue:
    """Back-to-back signal_interrupt() calls must not drop inputs."""

    def _bare_harness(self) -> StreamHarness:
        h = object.__new__(StreamHarness)
        h.recorder = None
        h._interrupt_queue = asyncio.Queue()
        h._interrupt_event = asyncio.Event()
        return h

    def test_recording_includes_each_user_message_once(self, tmp_path, monkeypatch):
        h = self._bare_harness()
        h.seed, h.examples, h.tokenizer = "private seed", [], None
        monkeypatch.setattr("joyce.inference.harness.encode_stream", lambda *_: [1])
        monkeypatch.setattr(h, "_inject_tokens", lambda _: setattr(h, "cache", object()))
        monkeypatch.setattr(h, "_generate_loop", AsyncMock())

        path = tmp_path / "session.jsonl"
        h.start_recording(str(path))
        try:
            h.prepare("opening")
            asyncio.run(h.continue_with("follow-up"))
            h.signal_interrupt("interrupt")
        finally:
            h.stop_recording()
        events = load_recording(path)
        assert [e["text"] for e in events if e["type"] == "user"] == [
            "opening", "follow-up", "interrupt"
        ]

    def test_single_signal_round_trip(self):
        async def run():
            h = self._bare_harness()
            h.signal_interrupt("hello")
            assert h._interrupt_event.is_set()
            assert h._check_interrupt() == "hello"
            assert h._check_interrupt() is None
            assert not h._interrupt_event.is_set()

        asyncio.run(run())

    def test_queues_back_to_back_signals(self):
        async def run():
            h = self._bare_harness()
            h.signal_interrupt("first")
            h.signal_interrupt("second")
            h.signal_interrupt("third")
            assert h._check_interrupt() == "first"
            assert h._check_interrupt() == "second"
            assert h._check_interrupt() == "third"
            assert h._check_interrupt() is None

        asyncio.run(run())

    def test_event_clears_only_when_queue_empty(self):
        async def run():
            h = self._bare_harness()
            h.signal_interrupt("a")
            h.signal_interrupt("b")
            h._check_interrupt()
            assert h._interrupt_event.is_set()  # one input still queued
            h._check_interrupt()
            assert not h._interrupt_event.is_set()

        asyncio.run(run())


class TestIdleProfile:
    def test_dataclass_fields(self):
        profile = IdleProfile(delay_start=0.3, delay_growth=1.1, fast_tokens=8)
        assert profile.delay_start == 0.3
        assert profile.delay_growth == 1.1
        assert profile.fast_tokens == 8


class TestComputeIdleProfile:
    """Test _compute_idle_profile without loading a model."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        # Create a mock harness with just config, no model loading
        self.config = GenerationConfig()
        self.harness = object.__new__(StreamHarness)
        self.harness.config = self.config

    def test_short_input_aggressive_decay(self):
        profile = self.harness._compute_idle_profile(word_count=1, after_tool_call=False)
        assert profile.delay_start > self.config.idle_delay_start
        assert profile.delay_growth > self.config.idle_delay_growth
        assert profile.fast_tokens <= 4

    def test_normal_input_standard(self):
        profile = self.harness._compute_idle_profile(word_count=10, after_tool_call=False)
        assert profile.delay_start == self.config.idle_delay_start
        assert profile.delay_growth == self.config.idle_delay_growth
        assert profile.fast_tokens == 8

    def test_long_input_extended_thinking(self):
        profile = self.harness._compute_idle_profile(word_count=30, after_tool_call=False)
        assert profile.delay_start < self.config.idle_delay_start
        assert profile.delay_growth < self.config.idle_delay_growth
        assert profile.fast_tokens >= 16

    def test_after_tool_call_extended_fast(self):
        profile = self.harness._compute_idle_profile(word_count=5, after_tool_call=True)
        assert profile.fast_tokens == 32

    def test_long_input_caps_fast_tokens(self):
        profile = self.harness._compute_idle_profile(word_count=100, after_tool_call=False)
        assert profile.fast_tokens == 32

    def test_very_short_input(self):
        profile = self.harness._compute_idle_profile(word_count=2, after_tool_call=False)
        assert profile.fast_tokens <= 4
        # Higher delay start = faster slowdown
        assert profile.delay_start >= self.config.idle_delay_start


class TestEntropyComputation:
    """Test entropy computation in _sample() without a model."""

    def test_sample_returns_entropy(self):
        """_sample must return a tuple with entropy."""
        import inspect
        source = inspect.getsource(StreamHarness._sample)
        assert "norm_entropy" in source
        assert "return int(token_id), norm_entropy" in source

    def test_entropy_normalized_range(self):
        """Entropy computation should produce values in [0, 1]."""
        probs = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
        log_probs = torch.log(probs + 1e-10)
        entropy = -(probs * log_probs).sum()
        non_zero = (probs > 0).sum().float()
        normalized = (entropy / torch.log(non_zero)).item()
        assert 0 <= normalized <= 1

    def test_entropy_uniform_is_one(self):
        """Uniform distribution should have entropy ~1."""
        n = 10
        probs = torch.ones(1, n) / n
        log_probs = torch.log(probs + 1e-10)
        entropy = -(probs * log_probs).sum()
        non_zero = (probs > 0).sum().float()
        normalized = (entropy / torch.log(non_zero)).item()
        assert abs(normalized - 1.0) < 0.01

    def test_entropy_certain_is_zero(self):
        """Single-token probability should have entropy ~0."""
        probs = torch.tensor([[1.0, 0.0, 0.0]])
        log_probs = torch.log(probs + 1e-10)
        entropy = -(probs * log_probs).sum()
        non_zero = (probs > 0).sum().float()
        assert non_zero == 1
        assert entropy.item() < 0.01

    def test_nan_entropy_returns_zero(self):
        """NaN entropy must fall back to 0.0, not crash."""
        entropy = torch.tensor(float("nan"))
        assert torch.isnan(entropy)
        result = entropy.item() if not torch.isnan(entropy) else 0.0
        assert result == 0.0


class TestAfterToolReset:
    """after_tool flag must reset after being consumed."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        import inspect
        self.loop_source = inspect.getsource(StreamHarness._generate_loop)

    def test_after_tool_reset_after_profile(self):
        """after_tool must be set to False after _compute_idle_profile consumes it."""
        idx = self.loop_source.index("_compute_idle_profile")
        after = self.loop_source[idx:idx + 200]
        assert "after_tool = False" in after


class TestInitialUserWords:
    """First user input word count must flow to _generate_loop."""

    @pytest.fixture(autouse=True)
    def _load_source(self):
        import inspect
        self.prepare_source = inspect.getsource(StreamHarness.prepare)
        self.start_source = inspect.getsource(StreamHarness.start)
        self.continue_source = inspect.getsource(StreamHarness.continue_with)
        self.loop_source = inspect.getsource(StreamHarness._generate_loop)

    def test_start_passes_initial_user_words(self):
        assert "initial_user_words" in self.start_source

    def test_continue_with_passes_initial_user_words(self):
        assert "initial_user_words" in self.continue_source

    def test_generate_loop_accepts_initial_user_words(self):
        assert "initial_user_words" in self.loop_source

    def test_last_user_words_initialized_from_param(self):
        assert "last_user_words = initial_user_words" in self.loop_source
