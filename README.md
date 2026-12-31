# Joyce

**Joyce is a Qwen3.5-4B fine-tune that never stops thinking.** It generates a continuous inner monologue by default; user messages and tool outputs drop into the live stream, and `<say>...</say>` marks what is spoken aloud.

**Weights:** [matchcase/joyce on Hugging Face](https://huggingface.co/matchcase/joyce) · **Author:** Sarthak Shah ([matchcase](https://github.com/matchcase)) · **License:** [GPLv3](LICENSE) · Python 3.11+

Illustrative stream trace:

```text
I am Joyce. I think before I speak, and I always have something on my mind.
<user>How do I reverse a linked list?</user>
Classic data structures question. Should cover iterative approach first...
<say>You can reverse a linked list iteratively using three pointers...</say>
wonder if they'll ask about the recursive version
<user>What about recursively?</user>
They want recursion too. Need to show the base case clearly...
<say>The recursive approach works by reversing the rest first, then fixing pointers.</say>
```

After `</say>`, Joyce continues thinking in **idle mode** with adaptive per-token exponential decay (slowing from ~3 tok/s toward ~1 tok/hour until the next user input wakes it up). Short inputs (1-2 words) decay quickly; longer inputs and tool outputs receive a larger full-speed post-speech thinking budget. User messages can interrupt mid-speech at any point.

---

## Quickstart

The default environment targets Linux, Python 3.11+, and CUDA 13 (`uv` + matching CUDA toolkit for compiled kernels). The test suite runs on CPU with the non-CUDA dependencies in [CI](.github/workflows/ci.yml) and the `Qwen3.5-4B-Base` tokenizer cached locally.

```bash
# Install dependencies from the repository root
uv sync

# Download pretrained merged weights into the default path
uv run hf download matchcase/joyce --local-dir outputs/joyce-v1-merged

# Launch the interactive TUI (4-bit quantization fits an 8 GB GPU)
./chat.sh

# Or invoke the TUI directly
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit
```

Or run the async stream harness directly from Python:

```python
import asyncio

from joyce.inference import StreamHarness

harness = StreamHarness(model_path="outputs/joyce-v1-merged", load_in_4bit=True)
asyncio.run(harness.start("What is consciousness?", max_tokens=256))
```

---

## Joyce v1 Model Details

| Property | Value |
|---|---|
| Base model | [Qwen/Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) (Apache 2.0, 4B params) |
| Special tokens | 10 tokens mapped onto inactive/native control slots (zero embedding resize) |
| Dataset | 4,684 validated streams (4,543 tokenized <= 2,048 tokens: 4,315 train / 228 val) from OASST2, WildChat, Capybara, and ToolACE |
| Training | QLoRA (4-bit NF4, `r=32`, `alpha=64`), 3 epochs / 810 steps on a single RTX 4060 8 GB (~96s/step) |
| Loss masking | Zero loss on `<user>...</user>`, `<tool_response>...</tool_response>`, and `<tools>...</tools>` |
| Held-out validation | **1.2743** token-weighted loss / **3.5762** perplexity on 228 held-out examples, 131,292 unmasked tokens ([results/val_loss_v1_merged.json](results/val_loss_v1_merged.json)) |

---

## Interactive Features

### Full-Screen TUI

Thinking tokens render in sage green; speech renders in bold warm cream.

| Key | Action |
|---|---|
| `Enter` | Send message (interrupts speech or idle thinking immediately) |
| `Shift+Enter` or `Alt+Enter` | Insert newline |
| `Ctrl+C` | Clear input / exit |
| `Ctrl+D` | Exit |
| `Shift+PageUp` / `PageDown` | Scroll stream output |

### Token Entropy Visualization

Color each generated token by normalized top-p sampling entropy (sage -> purple for inner monologue, cream -> amber for speech):

```bash
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit --entropy-viz
```

### Session Recording & Replay

Record every token with microsecond timestamps and replay sessions offline at any speed:

```bash
# Record a session
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit --record session.jsonl

# Replay at 2x speed
uv run python scripts/replay.py session.jsonl --speed 2.0
```

### Few-Shot Stream Examples & Dynamic Personality

Prepend example streams to steer style (`examples/terse.txt`, `examples/curious.txt`), or change the seed thought in-session (resets the stream for the next message):

```bash
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit --examples examples/terse.txt
```

```text
/personality I am a pirate who speaks only in sea metaphors.
```

### Tool Use

When the model emits `<tool_call>...</tool_call>`, the harness dispatches to `ToolRegistry` (built-in: `math_eval`, `current_time`) and injects `<tool_response>...</tool_response>` back into the stream. [examples/tool_demo.py](examples/tool_demo.py) registers two live external tools (`wiki_summary` and `define_word`) and prints the full thinking -> tool call -> tool response -> speech flow:

```bash
uv run python examples/tool_demo.py --4bit
```

---

## Training Your Own

### 1. Generate stream training data

Transform multi-turn conversations into stream format using the DeepSeek API for inner monologue synthesis. Copy `.env.example` to `.env` and set `DEEPSEEK_API_KEY`:

```bash
cp .env.example .env
uv run python scripts/generate_data.py
```

Joyce v1 targeted 5,000 conversations from OASST2, WildChat, Capybara, and ToolACE; 4,684 validated examples survived filtering and 4,543 entered the tokenized split.

### 2. Fine-tune with QLoRA

```bash
uv run python scripts/train.py
```

Default settings (`batch_size=1`, `grad_accum=16`, `max_seq_len=2048`, `epochs=3`) target an 8 GB GPU (~96s/step on an RTX 4060 8 GB).

### 3. Merge, evaluate, and run

```bash
# Merge LoRA adapter into the base model
uv run python -m joyce.train.run merge --adapter outputs/joyce-v1 --output outputs/joyce-v1-merged

# Evaluate the merged checkpoint on a locally prepared validation split (4-bit on 8 GB GPU)
uv run python scripts/eval_val_loss.py \
  --model outputs/joyce-v1-merged --dataset data/tokenized --fourbit \
  --output results/val_loss_local.json

# Launch the TUI on the merged checkpoint
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit
```

Writing to a separate file (`results/val_loss_local.json`) preserves the committed evaluation report (`results/val_loss_v1_merged.json`), which was measured on the original prepared validation split.

---

## Architecture & Documentation

- **Special tokens** ([docs/tokens.md](docs/tokens.md)): 10 control tokens reusing 6 inactive and 4 native Qwen3.5 slots; injected blocks (`<user>...</user>`, `<tool_response>...</tool_response>`, `<tools>...</tools>`) are loss-masked during training (`joyce/train/prepare.py`), while those 6 injected boundary tokens plus EOS are logit-banned at inference (`joyce/inference/harness.py`).
- **Inference harness** ([docs/inference.md](docs/inference.md)): manual KV cache management, async cancellable idle sleeps, adaptive idle decay, and mid-stream interruption handling.
- **CLI reference** ([docs/cli.md](docs/cli.md)): all flags for `tui.py`, `chat.py`, `generate_data.py`, `train.py`, `replay.py`, and `plot_training.py`.
- **Design spec & paper**: [SPEC.md](SPEC.md) · [paper/joyce.tex](paper/joyce.tex)
- **Model cards**: [Merged model card](docs/MODEL_CARD_MERGED.md) · [QLoRA adapter card](docs/MODEL_CARD_ADAPTER.md)

---

## Project Structure

```text
joyce/
  data/         # Dataset fetching, DeepSeek monologue synthesis, validation
  train/        # Tokenization, custom loss masking, QLoRA training & merge
  inference/    # StreamHarness (async generation + interrupts) & StreamRecorder
  tools/        # ToolRegistry and built-in tools (math_eval, current_time)
  tokens.py     # Special token definitions and encode/decode helpers
scripts/
  generate_data.py   # Build stream training dataset
  train.py           # Launch QLoRA fine-tuning
  eval_val_loss.py   # Token-weighted held-out validation loss
  tui.py             # Full-screen interactive TUI
  chat.py            # Minimal speech-only CLI chat
  replay.py          # Timed playback of recorded JSONL sessions
  plot_training.py   # Training loss, LR, dataset, and masking figures
examples/            # Few-shot stream prompts and live tool demo
docs/                # Token, inference, CLI guides and model cards
paper/               # LaTeX write-up and references
tests/               # pytest suite
```

---

## Development

```bash
# Run tests
uv run pytest

# Lint
uv run ruff check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for contribution and vulnerability-reporting guidelines.

## License

[GPLv3](LICENSE). The base model (`Qwen/Qwen3.5-4B-Base`) is licensed under Apache 2.0.
