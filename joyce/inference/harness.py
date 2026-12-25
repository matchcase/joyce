"""Continuous-thinking inference harness with async throttled idle generation.

The model thinks continuously. There is no pause token. The generation loop
runs until the harness interrupts it with user input. Two speed modes:

  - Fast: after </user> -> thinking toward response -> through <say>...</say>
  - Idle: after </say> -> per-token delay with smooth exponential decay
    Each idle token sleeps for delay seconds, growing by 1.1x each
    token until capping at ~1 tok/hour. Immediate slowdown after speech.

When user input arrives mid-generation, the harness:
  - If inside <say>: forces </say>, then injects <user>msg</user>
  - If thinking: injects <user>msg</user> directly

Uses plain transformers with manual KV cache management for full control
over the generation loop. Async architecture uses asyncio for cancellable
sleeps and clean interrupt handling.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import time
from dataclasses import dataclass, field

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

from joyce.inference.recorder import StreamRecorder
from joyce.tokens import (
    BANNED_TOKEN_IDS,
    TOKEN_MAP,
    decode_stream,
    encode_stream,
    setup_tokenizer,
)
from joyce.tools.registry import ToolRegistry, create_default_registry

log = logging.getLogger(__name__)


class BanTokensLogitsProcessor(LogitsProcessor):
    """Set logits to -inf for banned token IDs (user, /user)."""

    def __init__(self, banned_ids: list[int]):
        self.banned_ids = list(banned_ids)  # defensive copy

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        for tid in self.banned_ids:
            scores[:, tid] = float("-inf")
        return scores


class ForceTokenLogitsProcessor(LogitsProcessor):
    """Force a specific token on the next step, then deactivate."""

    def __init__(self):
        self.force_token_id: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        if self.force_token_id is not None:
            scores[:] = float("-inf")
            scores[:, self.force_token_id] = 0.0
            self.force_token_id = None
        return scores


@dataclass
class GenerationConfig:
    """Parameters controlling the continuous generation loop.

    Governs thinking limits, speech limits, idle throttling,
    adaptive idle scaling, and sampling (temperature/top-p).
    """

    max_think_tokens: int = 1024  # force <say> after N thinking tokens without speaking
    min_think_tokens: int = 64    # ban <say> for N tokens after </say> (cooldown)
    max_say_tokens: int = 512
    idle_delay_start: float = 0.3     # per-token delay right after </say> (sudden drop)
    idle_delay_growth: float = 1.1    # multiply delay by this each idle token
    idle_delay_cap: float = 3600.0    # max delay cap (~1 tok/h)
    adaptive_idle: bool = True        # scale idle profile by input complexity
    temperature: float = 0.7
    top_p: float = 0.9

    def __post_init__(self) -> None:
        if self.max_think_tokens <= 0:
            raise ValueError(f"max_think_tokens must be > 0, got {self.max_think_tokens}")
        if self.min_think_tokens < 0:
            raise ValueError(f"min_think_tokens must be >= 0, got {self.min_think_tokens}")
        if self.max_say_tokens <= 0:
            raise ValueError(f"max_say_tokens must be > 0, got {self.max_say_tokens}")
        if self.idle_delay_start <= 0:
            raise ValueError(f"idle_delay_start must be > 0, got {self.idle_delay_start}")
        if self.idle_delay_growth < 1.0:
            raise ValueError(f"idle_delay_growth must be >= 1.0, got {self.idle_delay_growth}")
        if self.idle_delay_cap < self.idle_delay_start:
            raise ValueError("idle_delay_cap must be >= idle_delay_start")
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")


@dataclass
class IdleProfile:
    """Adaptive idle parameters scaled by input complexity."""

    delay_start: float   # initial per-token delay after fast_tokens
    delay_growth: float  # multiplier per idle token
    fast_tokens: int     # tokens at full speed before delay starts


@dataclass
class GenerationStats:
    """Observable generation state, decoupled from the engine.

    Consumers (TUIs, status bars, dashboards) read these fields
    to display generation progress. The harness writes to them.
    """

    state: str = "idle"
    total_tokens: int = 0
    last_entropy: float = 0.0
    _timestamps: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=20)
    )

    @property
    def tokens_per_sec(self) -> float:
        """Compute recent token generation rate from sliding window."""
        ts = self._timestamps
        if len(ts) < 2:
            return 0.0
        elapsed = ts[-1] - ts[0]
        if elapsed <= 0:
            return 0.0
        return (len(ts) - 1) / elapsed

    def record_step(self) -> None:
        """Record that a token was generated."""
        self.total_tokens += 1
        self._timestamps.append(time.monotonic())


class StreamHarness:
    """Manages the continuous generation loop with async interrupt-on-input."""

    def __init__(
        self,
        model_path: str,
        seed: str = "I am Joyce. I think before I speak, and I always have something on my mind.",
        config: GenerationConfig | None = None,
        device: str | None = None,
        load_in_4bit: bool = False,
        examples: list[str] | None = None,
        tool_registry: ToolRegistry | None = None,
    ):
        """Load model and tokenizer, set up special tokens and processors.

        Args:
            model_path: HuggingFace model ID or local checkpoint path.
            seed: Initial thought that replaces a system prompt.
            config: Generation parameters (defaults to GenerationConfig()).
            device: Force a device; auto-detects CUDA if None.
            load_in_4bit: Use bitsandbytes NF4 quantization (for 8 GB VRAM).
            examples: Optional few-shot example streams prepended before the seed.
            tool_registry: Optional tool registry for function-calling dispatch.
        """
        self.config = config or GenerationConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.examples = examples or []
        self.tool_registry = tool_registry or create_default_registry()
        self.stats = GenerationStats()

        # Load model and tokenizer
        log.info("Loading model from %s...", model_path)
        if load_in_4bit:
            # Patch transformers v5 bug #43032 (spawn_materialize places bf16
            # weights on GPU before quantizing, OOMing 8GB cards). Shared with
            # the training entry point so the two never diverge.
            from joyce._transformers_patch import patch_spawn_materialize
            patch_spawn_materialize()

            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
            )
            self.model = self.model.to(self.device)
            self.model.eval()
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
            )
            self.model.eval()

        # Qwen3.5 is multimodal; AutoTokenizer may return a processor wrapping
        # the real tokenizer. Unwrap so setup_tokenizer() sees the right object.
        if hasattr(self.tokenizer, "tokenizer"):
            self.tokenizer = self.tokenizer.tokenizer

        # Set up special tokens
        setup_tokenizer(self.tokenizer)
        self.token_map = dict(TOKEN_MAP)
        self.seed = seed

        # Ban EOS + user/end-user tokens to prevent premature termination
        banned = list(BANNED_TOKEN_IDS)
        if self.tokenizer.eos_token_id is not None:
            banned.append(self.tokenizer.eos_token_id)

        # Logits processors
        self.ban_processor = BanTokensLogitsProcessor(banned)
        self.force_processor = ForceTokenLogitsProcessor()
        self.processors = LogitsProcessorList([self.ban_processor, self.force_processor])

        # KV cache and last-logits stash
        self.cache = None
        self._last_logits: torch.Tensor = torch.empty(0)

        # Stream recorder (optional, set via start_recording())
        self.recorder: StreamRecorder | None = None

        # Async interrupt mechanism. Queue holds pending user inputs so
        # rapid back-to-back signal_interrupt() calls don't lose any.
        # The event is set whenever the queue is non-empty so _idle_sleep
        # can wake without consuming the input itself.
        self._interrupt_queue: asyncio.Queue[str] = asyncio.Queue()
        self._interrupt_event = asyncio.Event()

    def start_recording(self, path: str) -> None:
        """Begin recording the token stream to a JSONL file."""
        self.recorder = StreamRecorder(path)
        self.recorder.start()

    def stop_recording(self) -> None:
        """Stop recording and close the file."""
        if self.recorder is not None:
            self.recorder.stop()
            self.recorder = None

    def on_token(self, text: str, kind: str) -> None:
        """Called for each token event during generation.

        Override in subclasses to customize display. Base implementation
        prints speech to stdout (for chat_loop). The recorder is notified
        separately and does not depend on this method.

        Args:
            text: Decoded token text or control tag name.
            kind: One of "thinking", "speaking", "control", "info".
        """
        if kind == "speaking":
            import sys
            sys.stdout.write(text)
            sys.stdout.flush()

    def on_tool_call(self, call_text: str, result_json: str) -> None:
        """Called once per completed tool call with full (untruncated) text.

        Override in subclasses to render tool calls in a custom way (e.g.
        prose summaries). Default is a no-op; the harness still emits the
        truncated `[tool call: ...]` and `[tool result: ...]` info lines
        through `on_token` for backward compatibility.

        Args:
            call_text: The XML body between <tool_call> and </tool_call>
                (e.g. `<function=foo><parameter=k>v</parameter></function>`).
            result_json: The JSON string returned by the tool registry.
        """

    def _emit(self, text: str, kind: str) -> None:
        """Emit a token event to the recorder and on_token callback."""
        if self.recorder is not None:
            self.recorder.record_token(text, kind)
        self.on_token(text, kind)

    def _forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run forward pass, updating the KV cache. Returns logits for last token."""
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                past_key_values=self.cache,
                use_cache=True,
            )
        self.cache = outputs.past_key_values
        return outputs.logits[:, -1, :]

    def _sample(self, logits: torch.Tensor) -> tuple[int, float]:
        """Sample a token from logits with temperature and top-p.

        Returns (token_id, normalized_entropy).
        """
        dummy_ids = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        logits = self.processors(dummy_ids, logits)

        if self.config.temperature > 0:
            logits = logits / self.config.temperature
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumsum = torch.cumsum(probs, dim=-1)
            mask = cumsum - probs > self.config.top_p
            sorted_logits[mask] = float("-inf")
            probs = torch.softmax(sorted_logits, dim=-1)

            # Normalized entropy: 0 = certain, 1 = uniform among top-p tokens
            log_probs = torch.log(probs + 1e-10)
            entropy = -(probs * log_probs).sum()
            non_zero = (probs > 0).sum().float()
            if non_zero > 1 and not torch.isnan(entropy):
                norm_entropy = min(
                    (entropy / torch.log(non_zero)).item(), 1.0
                )
            else:
                norm_entropy = 0.0

            idx = torch.multinomial(probs, num_samples=1)
            token_id = sorted_indices[0, idx[0, 0]].item()
        else:
            norm_entropy = 0.0
            token_id = logits.argmax(dim=-1).item()

        return int(token_id), norm_entropy

    def _inject_tokens(self, token_ids: list[int]) -> None:
        """Forward-pass a token sequence, stashing logits from the last position."""
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        self._last_logits = self._forward(ids)

    def _check_interrupt(self) -> str | None:
        """Pop the next pending user input, if any."""
        try:
            inp = self._interrupt_queue.get_nowait()
        except asyncio.QueueEmpty:
            return None
        if self._interrupt_queue.empty():
            self._interrupt_event.clear()
        return inp

    def signal_interrupt(self, user_input: str) -> None:
        """Signal the generation loop that user input has arrived.

        Safe to call multiple times in quick succession; each input is queued
        and consumed in order by the generation loop.
        """
        if self.recorder is not None:
            self.recorder.record_user(user_input)
        self._interrupt_queue.put_nowait(user_input)
        self._interrupt_event.set()

    def inject_seed(self, new_seed: str) -> None:
        """Stage a new seed thought; takes effect on the next prepare() call.

        Only updates self.seed; the next prepare() always rebuilds the
        full prompt (examples + seed + first input) from scratch and
        resets the KV cache, so an immediate forward pass here would be
        thrown away. Callers that need an in-stream identity swap should
        construct one explicitly.
        """
        if self.recorder is not None:
            self.recorder.record_seed_change(new_seed)
        self.seed = new_seed

    def _compute_idle_profile(
        self, word_count: int, after_tool_call: bool
    ) -> IdleProfile:
        """Scale idle behavior based on user input length and context."""
        cfg = self.config

        if after_tool_call:
            # Extended fast phase to process tool results
            return IdleProfile(
                delay_start=cfg.idle_delay_start,
                delay_growth=1.05,
                fast_tokens=32,
            )

        if word_count <= 2:
            # Short input ("yes", "ok") -> quick response, aggressive decay
            return IdleProfile(
                delay_start=cfg.idle_delay_start * 1.5,
                delay_growth=min(cfg.idle_delay_growth + 0.05, 2.0),
                fast_tokens=4,
            )

        if word_count <= 15:
            # Normal input -> standard behavior
            return IdleProfile(
                delay_start=cfg.idle_delay_start,
                delay_growth=cfg.idle_delay_growth,
                fast_tokens=8,
            )

        # Long input -> extended thinking budget
        return IdleProfile(
            delay_start=cfg.idle_delay_start * 0.7,
            delay_growth=max(1.02, cfg.idle_delay_growth - 0.05),
            fast_tokens=min(word_count, 32),
        )

    async def _idle_sleep(self, delay: float) -> bool:
        """Sleep for delay seconds, but wake early on interrupt.

        Returns True if interrupted, False if sleep completed normally.
        """
        try:
            await asyncio.wait_for(self._interrupt_event.wait(), timeout=delay)
            return True  # event was set, interrupted
        except TimeoutError:
            return False  # sleep completed normally

    async def _generate_loop(
        self, max_tokens: int = 0, initial_user_words: int = 0
    ) -> None:
        """Core autoregressive loop: generate continuously until interrupted.

        Args:
            max_tokens: If > 0, stop after generating this many tokens and return.
                        If 0 (default), run forever (for async chat_loop).
            initial_user_words: Word count of the first user input, for
                        adaptive idle profiling.

        Speed modes:
          - Fast (after </user>, before and during <say>): generate at full speed
          - Idle (after </say>): per-token delay with smooth exponential decay

        Tool-use: when <tool_call>...</tool_call> is detected, the harness
        dispatches to the tool registry and injects the result as
        <tool_response>...</tool_response>.
        """
        say_id = self.token_map["<say>"]
        end_say_id = self.token_map["</say>"]
        tool_call_id = self.token_map["<tool_call>"]
        end_tool_call_id = self.token_map["</tool_call>"]

        inside_say = False
        inside_tool_call = False
        tool_call_tokens: list[int] = []
        idle = False  # True after </say>, False after </user>
        say_tokens = 0
        think_tokens = 0  # tokens since last </say> or </user> without speaking
        generated = 0
        self.stats.state = "thinking"
        logits = self._last_logits
        cfg = self.config

        # Per-token idle delay, reset when entering idle mode
        idle_delay = cfg.idle_delay_start
        idle_growth = cfg.idle_delay_growth
        idle_fast_remaining = 0
        last_user_words = initial_user_words
        after_tool = False

        while True:
            if max_tokens > 0 and generated >= max_tokens:
                return

            # Check for user interrupt
            user_input = self._check_interrupt()
            if user_input is not None:
                if inside_say:
                    self._emit("\n[interrupted mid-say]\n", "info")
                    self._emit("\n", "speaking")
                    end_say_ids = [end_say_id]
                    self._inject_tokens(end_say_ids)
                    inside_say = False
                if inside_tool_call:
                    self._emit("\n[interrupted mid-tool-call]\n", "info")
                    self._inject_tokens([end_tool_call_id])
                    inside_tool_call = False
                    tool_call_tokens = []

                prompt = f"<user>{user_input}</user>"
                token_ids = encode_stream(prompt, self.tokenizer)
                self._emit(f"[injecting: {len(token_ids)} tokens]\n", "info")
                self._inject_tokens(token_ids)
                logits = self._last_logits
                idle = False
                think_tokens = 0
                last_user_words = len(user_input.split())
                after_tool = False
                self.stats.state = "thinking"
                continue

            # Idle throttle: fast tokens at full speed, then exponential delay
            if idle and not inside_say:
                if idle_fast_remaining > 0:
                    idle_fast_remaining -= 1
                else:
                    interrupted = await self._idle_sleep(idle_delay)
                    if interrupted:
                        continue  # re-enter loop to handle interrupt
                    idle_delay = min(idle_delay * idle_growth, cfg.idle_delay_cap)

            # Structural mask: ban tokens that would create invalid state
            # transitions in Joyce's grammar. Without this, the model can
            # sample </say> in thinking mode (stray close tags), open <say>
            # while already speaking, etc., and the harness would happily
            # process the spurious state change.
            #
            # Mutating in place is safe: `logits` is either the slice
            # returned by the previous _forward (whose owning tensor goes
            # out of scope on the next iteration) or _last_logits (read
            # exactly once at the top of this function and overwritten by
            # every interrupt/tool injection before being read again).
            banned_now: list[int] = []
            if not inside_say:
                banned_now.append(end_say_id)
            if not inside_tool_call:
                banned_now.append(end_tool_call_id)
            if inside_say or inside_tool_call:
                banned_now.append(say_id)
                banned_now.append(tool_call_id)
            # Cooldown: ban <say> for N tokens after </say> to prevent
            # rapid re-speaking. Layered on top of the structural mask.
            if cfg.min_think_tokens > 0 and think_tokens < cfg.min_think_tokens and idle:
                banned_now.append(say_id)
            for tid in banned_now:
                logits[:, tid] = float("-inf")

            token_id, entropy = self._sample(logits)
            self.stats.last_entropy = entropy

            if token_id == say_id:
                inside_say = True
                say_tokens = 0
                think_tokens = 0
                idle = False
                self.stats.state = "speaking"
                self._emit("<say>", "control")
            elif token_id == end_say_id:
                inside_say = False
                idle = True
                self.stats.state = "idle"
                # Reset delay for new idle phase
                if cfg.adaptive_idle:
                    profile = self._compute_idle_profile(
                        last_user_words, after_tool
                    )
                    after_tool = False  # consume, don't persist across turns
                    idle_delay = profile.delay_start
                    idle_growth = profile.delay_growth
                    idle_fast_remaining = profile.fast_tokens
                else:
                    idle_delay = cfg.idle_delay_start
                    idle_growth = cfg.idle_delay_growth
                    idle_fast_remaining = 0
                self._emit("\n", "speaking")
                self._emit("</say>", "control")
            elif token_id == tool_call_id:
                inside_tool_call = True
                tool_call_tokens = []
                idle = False
                self._emit("<tool_call>", "control")
            elif token_id == end_tool_call_id:
                inside_tool_call = False
                tc_text = decode_stream(tool_call_tokens, self.tokenizer)
                self._emit(f"</tool_call>\n[tool call: {tc_text[:100]}]\n", "info")
                # Async dispatch keeps the event loop free during blocking
                # tool work (HTTP, subprocess, etc.); TUI status bar and
                # interrupt handling stay responsive instead of freezing.
                result_json = await self.tool_registry.dispatch_async(tc_text)
                response = f"<tool_response>{result_json}</tool_response>"
                response_ids = encode_stream(response, self.tokenizer)
                self._inject_tokens(response_ids)
                logits = self._last_logits
                self._emit(f"[tool result: {result_json[:100]}]\n", "info")
                self.on_tool_call(tc_text, result_json)
                after_tool = True
                continue
            elif inside_tool_call:
                tool_call_tokens.append(token_id)
                text = decode_stream([token_id], self.tokenizer)
                self._emit(text, "info")
            else:
                text = decode_stream([token_id], self.tokenizer)
                if inside_say:
                    self._emit(text, "speaking")
                    say_tokens += 1
                else:
                    self._emit(text, "thinking")

            # Track thinking tokens (not inside say or tool_call)
            if not inside_say and not inside_tool_call:
                think_tokens += 1

            # Safety: force <say> if thinking too long without speaking
            if not inside_say and not inside_tool_call and think_tokens >= cfg.max_think_tokens:
                self._emit("\n[forced <say>]\n", "info")
                self.force_processor.force_token_id = say_id

            # Safety: force </say> if speaking too long
            if inside_say and say_tokens >= cfg.max_say_tokens:
                self._emit("\n[forced </say>]\n", "info")
                self.force_processor.force_token_id = end_say_id

            # Forward pass for next token
            generated += 1
            self.stats.record_step()
            logits = self._forward(
                torch.tensor([[token_id]], dtype=torch.long, device=self.device)
            )

            # Yield to event loop periodically for responsive input handling
            if generated % 8 == 0:
                await asyncio.sleep(0)

    def prepare(self, first_input: str) -> None:
        """Build prompt from seed + first input, inject tokens, reset cache.

        Call this before generate() to set up the initial stream. This is
        the synchronous half of what start() does. Also drains any
        interrupts left over from a previous bounded generate() call;
        otherwise they'd be replayed as if fresh on the next loop start.
        """
        self.cache = None
        while not self._interrupt_queue.empty():
            try:
                self._interrupt_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._interrupt_event.clear()
        parts = list(self.examples)
        parts.append(f"{self.seed}<user>{first_input}</user>")
        prompt = "".join(parts)
        token_ids = encode_stream(prompt, self.tokenizer)
        if self.recorder is not None:
            self.recorder.record_user(first_input)
        self._emit(f"[prompt: {len(token_ids)} tokens]\n", "info")
        self._inject_tokens(token_ids)

    async def generate(self, max_tokens: int = 0, initial_user_words: int = 0) -> None:
        """Run the generation loop. Call prepare() first.

        This is the async half of what start() does. Split from prepare()
        so callers can inject tokens synchronously, then spawn generation
        as a background task.
        """
        await self._generate_loop(
            max_tokens=max_tokens,
            initial_user_words=initial_user_words,
        )

    async def start(self, first_input: str, max_tokens: int = 0) -> None:
        """Initialize the stream with seed thought + first user input."""
        self.prepare(first_input)
        await self.generate(
            max_tokens=max_tokens,
            initial_user_words=len(first_input.split()),
        )

    async def continue_with(self, user_input: str, max_tokens: int = 0) -> None:
        """Inject new user input and resume generation."""
        if self.cache is None:
            raise RuntimeError("Call start() before continue_with().")

        prompt = f"<user>{user_input}</user>"
        token_ids = encode_stream(prompt, self.tokenizer)
        if self.recorder is not None:
            self.recorder.record_user(user_input)
        self._emit(f"[injecting: {len(token_ids)} tokens]\n", "info")
        self._inject_tokens(token_ids)
        await self._generate_loop(
            max_tokens=max_tokens,
            initial_user_words=len(user_input.split()),
        )

    async def chat_loop(self) -> None:
        """Interactive chat loop with async generation.

        Generation runs as an async task. User input from stdin interrupts
        via the async event mechanism. Idle sleeps are cancellable.
        """
        print("Joyce Stream-of-Consciousness Chat")
        print("Type 'quit' or 'exit' to end.\n")

        loop = asyncio.get_running_loop()
        gen_task: asyncio.Task | None = None

        try:
            first = await loop.run_in_executor(None, lambda: input("You: ").strip())
            if not first or first.lower() in ("quit", "exit"):
                return

            self.prepare(first)

            # Start generation as a background task
            gen_task = asyncio.create_task(
                self.generate(initial_user_words=len(first.split()))
            )

            while True:
                user_input = await loop.run_in_executor(
                    None, lambda: input("\nYou: ").strip()
                )
                if not user_input or user_input.lower() in ("quit", "exit"):
                    break
                print()
                self.signal_interrupt(user_input)

        except (KeyboardInterrupt, EOFError):
            print("\n\nBye.")
        finally:
            if gen_task is not None and not gen_task.done():
                gen_task.cancel()
                # Surface any non-cancellation exception
                await asyncio.gather(gen_task, return_exceptions=True)
