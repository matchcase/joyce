# CLI Reference

All scripts are run via `uv run python scripts/<script>.py`.

## tui.py (Full-screen chat)

Interactive TUI with thinking display, status bar, and streaming output.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model` | path | required | Local merged model directory |
| `--seed` | string | "I am Joyce. I think before I speak, and I always have something on my mind." | Initial thought (replaces system prompt) |
| `--max-think` | int | 1024 | Force `<say>` after N thinking tokens without speaking |
| `--max-say` | int | 512 | Force `</say>` after N speech tokens |
| `--temperature` | float | 0.7 | Sampling temperature (0 = greedy) |
| `--top-p` | float | 0.9 | Nucleus sampling threshold |
| `--4bit` | flag | off | Load with NF4 quantization (for 8 GB VRAM) |
| `--entropy-viz` | flag | off | Color tokens by sampling entropy |
| `--adaptive-idle` / `--no-adaptive-idle` | flag | on | Scale idle delay by input complexity |
| `--record` | path | none | Record session to JSONL file |
| `--examples` | paths | none | Few-shot example stream files to prepend |

### In-session commands

| Command | Action |
|---------|--------|
| `/personality <text>` | Start a fresh stream with this seed on the next message |
| `quit` or `exit` | Exit the TUI |

## chat.py (Simple CLI chat)

Minimal stdin/stdout chat without the TUI framework.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model` | path | required | Local merged model directory |
| `--seed` | string | "I am Joyce. I think before I speak, and I always have something on my mind." | Initial thought |
| `--max-think` | int | 1024 | Force `<say>` after N thinking tokens |
| `--max-say` | int | 512 | Force `</say>` after N speech tokens |
| `--temperature` | float | 0.7 | Sampling temperature |
| `--top-p` | float | 0.9 | Nucleus sampling threshold |
| `--4bit` | flag | off | NF4 quantization |
| `--adaptive-idle` / `--no-adaptive-idle` | flag | on | Scale idle delay by input complexity |
| `--record` | path | none | Record session to JSONL file |
| `--examples` | paths | none | Few-shot example stream files to prepend |

## generate_data.py (Training data)

Run the full data pipeline: fetch → DeepSeek transform → validate.
Requires `DEEPSEEK_API_KEY` in `.env` or the environment.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--skip-fetch` | flag | off | Reuse existing `data/raw/conversations.jsonl` |
| `--skip-transform` | flag | off | Reuse existing processed JSONL |
| `--remove-invalid` | flag | off | Strip invalid examples from processed JSONL after validation |
| `--raw-path` | path | data/raw/conversations.jsonl | Raw conversations output |
| `--processed-path` | path | data/processed/stream_examples.jsonl | Processed stream output |

## train.py (Training)

QLoRA fine-tune on a base model. Tokenizes first, then trains.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--skip-prepare` | flag | off | Reuse existing tokenized dataset |
| `--processed-path` | path | data/processed/stream_examples.jsonl | Source examples |
| `--tokenized-path` | path | data/tokenized | Tokenized dataset dir |
| `--output` | path | outputs/joyce-v1 | Checkpoint output dir |
| `--model` | string | Qwen/Qwen3.5-4B-Base | Base model |
| `--epochs` | int | 3 | Training epochs |
| `--batch-size` | int | 1 | Per-device batch size |
| `--grad-accum` | int | 16 | Gradient accumulation steps |
| `--lr` | float | 2e-4 | Learning rate |
| `--max-seq-len` | int | 2048 | Maximum sequence length |
| `--max-steps` | int | -1 | If `>0`, override epochs with step count (validation runs) |
| `--lora-r` | int | 32 | LoRA rank |
| `--lora-alpha` | int | 64 | LoRA alpha |
| `--weight-decay` | float | 0.01 | Optimizer weight decay |
| `--eval-fraction` | float | 0.05 | Fraction of dataset held out for eval |
| `--warmup-ratio` | float | 0.05 | Cosine warmup ratio |

The `joyce/train/run.py` module also exposes a `merge` subcommand for merging
a LoRA adapter back into the base model:

```bash
uv run python -m joyce.train.run merge --adapter outputs/joyce-v1 --output outputs/joyce-v1-merged
```

## replay.py (Session replay)

Replay a recorded JSONL session with timed text and fixed colors. See the
[demo capture guide](DEMO_CAPTURE.md) for live entropy colors.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| positional | path | required | JSONL recording file |
| `--speed` | float | 1.0 | Playback speed multiplier |
| `--raw` | flag | off | Also show hidden control tokens (e.g. `<say>`, `<tool_call>` tags) |

## plot_training.py (Training curves)

Plot loss, learning rate, dataset composition, and label-mask breakdown.
The source chart shows target proportions. Masking requires the tokenized
dataset. Loss and learning rate require the training log.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--log` | path | outputs/joyce-v1/train_log.json | Path to `train_log.json` |
| `--out` | path | figures/ | Output directory for figures |
| `--tokenized` | path | data/tokenized | Tokenized dataset dir, for the masking breakdown |
