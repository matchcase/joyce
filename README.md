# Joyce

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

A continuous stream-of-consciousness language model. Instead of the standard user/assistant turn-based chat, Joyce thinks continuously as an inner monologue. User input is injected into the stream. Speech is a deliberate act the model performs within the flow of thought.

## How it works

The model generates a single unbroken token stream. Ten special tokens control the interaction:

```
I am Joyce. I think before I speak, and I always have something on my mind.
<user>How do I reverse a linked list?</user>
Classic data structures question. Should cover iterative approach first...
<say>You can reverse a linked list iteratively using three pointers...</say>
wonder if they'll ask about the recursive version
<user>What about recursively?</user>
They want recursion too. Need to show the base case clearly...
<say>The recursive approach works by reversing the rest first, then fixing pointers.</say>
```

Joyce’s generated prose outside `<say>` is its inner monologue. The TUI displays it alongside speech. The simple CLI prints only speech. The model decides when and what to say. User messages are injected mid-stream and can interrupt speech.

After speaking, the model continues thinking at a decaying rate (idle mode), slowing from ~3 tok/s down to near-zero until the next user message wakes it up. Idle decay adapts to input complexity: short inputs decay faster, long inputs get more thinking budget.

## Quickstart

The default environment targets Linux, Python 3.11+ and CUDA 13. Install `uv`
and a matching CUDA toolkit for the compiled kernels. The offline tests can
run on CPU with the dependencies in [CI](.github/workflows/ci.yml) and the
Qwen3.5-4B-Base tokenizer cached locally.

```bash
# From the Joyce source directory, next to pyproject.toml
uv sync

# Download the pretrained weights into the default model path
uv run hf download matchcase/joyce --local-dir outputs/joyce-v1-merged

# Chat with the model (4-bit quantization for 8GB VRAM)
./chat.sh

# Or directly:
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit
```

The model path above (`outputs/joyce-v1-merged`) is what `chat.sh` expects;
point `--model` elsewhere if you trained your own (see [Training your own](#training-your-own)).

### TUI controls

| Key | Action |
|-----|--------|
| Enter | Send message |
| Shift+Enter or Alt+Enter | Newline |
| Ctrl+C | Clear input / exit |
| Ctrl+D | Exit |
| Shift+PageUp/Down | Scroll output |

Thinking tokens appear in sage green. Speech appears in bold warm cream, separated by blank lines.

### Entropy visualization

Color each token by sampling uncertainty. Low-entropy (confident) tokens stay the base color; high-entropy (uncertain) tokens shift toward an accent color (sage to purple for thinking, cream to amber for speech):

```bash
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit --entropy-viz
```

### Stream recording

Record a session and replay it with faithful timing:

```bash
# Record
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit --record session.jsonl

# Replay at 2x speed
uv run python scripts/replay.py session.jsonl --speed 2.0
```

See [Capture 15 seconds of Joyce](docs/DEMO_CAPTURE.md) for a live entropy demo
and the differences between screen capture and JSONL replay.

### Few-shot examples

Prepend example streams to teach the model a specific interaction style:

```bash
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit --examples examples/terse.txt
```

### Dynamic personality

Set a new seed for the next message. This starts a fresh stream and resets context.

```
/personality I am a pirate who speaks only in sea metaphors.
```

### Tool use

The model can call registered tools (built-in: `math_eval`, `current_time`). When it generates `<tool_call>`, the harness dispatches to the tool registry and injects the result. See `examples/tool_demo.py` for an end-to-end demo that registers two extra real tools, `wiki_summary` (Wikipedia REST API) and `define_word` (dictionaryapi.dev), alongside the built-ins, and prints the full thinking → tool call → tool response → speech flow:

```bash
uv run python examples/tool_demo.py --4bit
```

## Training your own

### 1. Generate training data

Transform multi-turn conversations into stream format using DeepSeek API for
inner monologue generation. Set `DEEPSEEK_API_KEY` first (copy `.env.example`
to `.env` and add your key):

```bash
cp .env.example .env   # then edit .env and set DEEPSEEK_API_KEY
uv run python scripts/generate_data.py
```

Joyce v1 targeted 5,000 conversations from OASST2, WildChat, Capybara and ToolACE.
Of 4,684 validated examples, 4,543 entered the tokenized split.

### 2. Train

QLoRA fine-tune on Qwen3.5-4B-Base:

```bash
uv run python scripts/train.py
```

Runs on an RTX 4060 8GB at ~60s/step (batch_size=1, grad_accum=16, seq_len=2048).

### 3. Merge and run

Training writes a LoRA adapter to `outputs/joyce-v1`. Merge it into the base
model, then launch the TUI:

```bash
uv run python -m joyce.train.run merge --adapter outputs/joyce-v1 --output outputs/joyce-v1-merged
uv run python scripts/tui.py --model outputs/joyce-v1-merged --4bit
```

## Architecture

- **Base model**: [Qwen/Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) (Apache 2.0)
- **Special tokens**: 10 tokens mapped to inactive or native control token slots (no embedding resize)
- **Training**: QLoRA with custom loss masking (zero loss on user input and tool responses)
- **Inference**: Manual KV cache management with async generation loop, cancellable idle sleeps, logit-banned control tokens

See [SPEC.md](SPEC.md) for the full design document and [docs/](docs/) for detailed guides.

## Project structure

```
joyce/
  data/         # Dataset fetching, DeepSeek monologue generation, stream transforms
  train/        # QLoRA training with custom loss masking
  inference/    # StreamHarness: continuous generation with async interrupts
                # StreamRecorder: JSONL session recording with timestamps
  tools/        # Tool registry and built-in tools (math, time)
  tokens.py     # Special token definitions and encode/decode helpers
scripts/
  generate_data.py   # Build training dataset
  train.py           # Launch training
  tui.py             # Full-screen chat TUI
  chat.py            # Simple CLI chat
  replay.py          # Replay recorded sessions with faithful timing
  plot_training.py   # Training loss/LR curves
docs/                # Design docs and guides
tests/               # pytest suite
```

## Development

```bash
# Run tests
uv run pytest

# Lint
uv run ruff check joyce/ scripts/ tests/
```

## License

[GPLv3](LICENSE)
