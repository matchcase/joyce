# Joyce Implementation Notes

## v0.1

### Stream Recording & Playback
- `joyce/inference/recorder.py`: JSONL recorder with microsecond timestamps
- `scripts/replay.py`: faithful-timing playback
- `--record session.jsonl` flag on both TUI and CLI

### Real Tool Execution
- `joyce/tools/registry.py`: tool registry with dispatch
- Built-in tools: `math_eval`, `current_time`
- Harness dispatches tool calls to registry instead of stub

### Dynamic Seed Injection
- `harness.inject_seed(new_seed)`: changes personality mid-stream
- `/personality <text>` command in TUI

### Few-Shot Prepended Streams
- `--examples file1.txt file2.txt`: prepend example streams before seed
- `harness._build_prompt()` concatenates examples + seed + first input

### UX Beautification
- Dark indigo/teal/warm-white color theme (20+ style entries)
- Status bar: state indicator (●/○ thinking/speaking/idle), tok/s, token count
- Box-drawing `Frame` around input area
- `ScrollbarMargin` on output window
- Turn separators: styled `───` rules with teal user message
- Typing indicator: "thinking..." in status bar during generation
- Styled welcome header with `◆ Joyce` branding
- State tracking in harness: `_state`, `_total_tokens`, `tokens_per_sec` property

### Adaptive Idle Delay
- `IdleProfile` dataclass: `delay_start`, `delay_growth`, `fast_tokens`
- `_compute_idle_profile(word_count, after_tool_call)`: scales delay
  based on message length (longer question = more thinking budget)
- Short inputs (≤2 words) → 4 fast tokens, 1.5x delay start, aggressive growth
- Normal inputs (3–15 words) → 8 fast tokens, standard delay
- Long inputs (16+ words) → up to 32 fast tokens, slower growth
- After tool calls → 32 fast tokens for result processing
- `--adaptive-idle` / `--no-adaptive-idle` CLI flag (default: on)

### Token Entropy Visualization
- Normalized entropy computed in `_sample()`: `-(p * log(p)).sum() / log(K)` where K = non-zero top-p tokens
- `_last_entropy` stored on harness, read by TUI `_token_style()`
- 16-bin pre-computed color gradients: cream→amber (say), sage→purple (thinking)
- TUI maps entropy to inline hex color styles via `_lerp_color()`
- `--entropy-viz` CLI flag
