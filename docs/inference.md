# Inference Guide

How the continuous generation loop works, and how to use its features.

## StreamHarness

`joyce.inference.harness.StreamHarness` is the core runtime. It loads a model,
manages the KV cache, and runs an async generation loop that can be interrupted
by user input at any point.

### Lifecycle

```python
import asyncio

from joyce.inference.harness import GenerationConfig, StreamHarness


async def main() -> None:
    config = GenerationConfig(temperature=0.7, max_say_tokens=512)
    harness = StreamHarness(model_path="outputs/joyce-v1-merged", config=config)

    # Start with first user input (builds seed + prompt, begins generation)
    await harness.start("Hello!", max_tokens=128)

    # Once the bounded call returns, continue from the existing cache
    await harness.continue_with("Tell me more.", max_tokens=128)

    # Or use the built-in stdin chat loop:
    # await harness.chat_loop()


asyncio.run(main())
```

Without a token limit, generation runs continuously. Use
`harness.signal_interrupt("Tell me more.")` from another task on the same
event loop to inject a message while generation is active.

### Generation states

The loop moves through three states:

1. **Thinking** (after `</user>` or `</tool_response>`): full-speed generation.
   The TUI shows the inner monologue. The simple CLI hides it.
2. **Speaking** (inside `<say>...</say>`): full-speed generation.
   Tokens are streamed to the user. Capped at `max_say_tokens`.
3. **Idle** (after `</say>`): exponentially decaying speed.
   The model continues thinking but slows down. User input wakes it up instantly.

### Idle throttling

After each `</say>`, the idle delay starts at `idle_delay_start` (default 0.3s)
and multiplies by `idle_delay_growth` (default 1.1x) each token, up to
`idle_delay_cap` (default 3600s, ~1 tok/hr).

With `adaptive_idle=True` (default), the delay profile scales by input length and tool-call context:

| Input type | Fast tokens | Delay start | Growth rate |
|-----------|-------------|-------------|-------------|
| Short (1-2 words) | 4 | 1.5x base | Aggressive |
| Normal (3-15 words) | 8 | 1x base | Standard |
| Long (16+ words) | up to 32 | 0.7x base | Gentle |
| After tool call | 32 | 1x base | Gentle |

"Fast tokens" run at full speed before the delay kicks in, giving the model
a burst of thinking right after it stops speaking.

### Tool use

Register tools via `ToolRegistry`:

```python
from joyce.tools.registry import create_default_registry

registry = create_default_registry()  # math_eval + current_time
harness = StreamHarness(model_path="...", tool_registry=registry)
```

When the model generates a tool call
(`<tool_call><function=math_eval><parameter=expression>2+2</parameter></function></tool_call>`),
the harness:
1. Parses the `<function=...>` / `<parameter=...>` XML body
2. Dispatches to the registered function
3. Injects the function's JSON return value as
   `<tool_response>{"result": 4}</tool_response>` into the stream
4. Resumes generation (the model sees the result and can react)

### Stream recording

Record every token with microsecond timestamps:

```python
import asyncio


async def record_session(harness) -> None:
    harness.start_recording("session.jsonl")
    try:
        await harness.start("Hello!", max_tokens=128)
    finally:
        harness.stop_recording()


asyncio.run(record_session(harness))
```

Each line in the JSONL file contains:
- `ts`: seconds since recording start (microsecond precision)
- `type`: event type (`token`, `user`, `seed_change`, `system`)
- `kind`: for `token` events, one of `thinking` | `speaking` | `control` | `info`
- `text`: decoded text (control sequences stripped)

Replay with `scripts/replay.py` for faithful-timing playback.

### Few-shot examples

Prepend example streams before the seed to teach interaction style:

```python
harness = StreamHarness(
    model_path="...",
    examples=["example stream text here..."],
)
```

Example files should contain complete stream sequences (thinking + `<say>` + `<user>` blocks).

## GenerationConfig

All parameters with defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_think_tokens` | 1024 | Force `<say>` after N thinking tokens |
| `min_think_tokens` | 64 | Cooldown before another `<say>` in idle mode |
| `max_say_tokens` | 512 | Force `</say>` after N speech tokens |
| `idle_delay_start` | 0.3 | Initial per-token delay in idle mode (seconds) |
| `idle_delay_growth` | 1.1 | Delay multiplier per idle token |
| `idle_delay_cap` | 3600.0 | Maximum delay cap (seconds) |
| `adaptive_idle` | True | Scale idle profile by input length and tool-call context |
| `temperature` | 0.7 | Sampling temperature (0 = greedy) |
| `top_p` | 0.9 | Nucleus sampling threshold |

## Entropy visualization

When enabled in the TUI (`--entropy-viz`), each token is colored by sampling
uncertainty using 16-bin gradients:

- **Thinking tokens**: sage green (#5c7a6f) at low entropy, soft purple (#7b5ea7) at high
- **Speech tokens**: warm cream (#e8dcc8) at low entropy, amber (#e5a84b) at high

Entropy is computed after top-p filtering as `H = -sum(p * log(p))`, normalized
by `log(K)` where K is the number of non-zero probability tokens. This gives a
value in [0, 1] where 0 means the model is certain and 1 means it's choosing
uniformly among its top-p candidates.

Useful for:
- Spotting where the model is uncertain (high entropy tokens glow amber/purple)
- Identifying confident vs. exploratory thinking
- Debugging degenerate sampling (everything uniform = something is wrong)
