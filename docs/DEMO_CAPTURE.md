# Capture 15 seconds of Joyce

Use the [quickstart](../README.md#quickstart) environment and a local merged
checkpoint. In a dark, true-color terminal, use roughly 90 columns and 24 rows.
Hide the title bar, shell prompt and notifications. Capture just the terminal
at 1920 × 1080 and 30 fps.

## Record the live colors

From the repository root, pick a fresh JSONL filename for each take.

```bash
HF_HUB_OFFLINE=1 uv run --offline --no-sync python scripts/tui.py \
  --model outputs/joyce-v1-merged --4bit --entropy-viz \
  --examples examples/terse.txt --record take-01.jsonl
```

Start screen recording once the input box appears. The [terse example](../examples/terse.txt)
encourages short replies. Record a little extra and trim to these beats.

| Time | What to show |
| --- | --- |
| 0–5 s | Submit “Why is the sky blue?” and let the sage thinking text appear. |
| 5–10 s | Show the cream reply, then hold for the first few idle thoughts. |
| 10–15 s | Send “And at sunset?” during a thought. Keep the change of topic in frame. |

Stop the screen capture before pressing **Ctrl+D**. Review the clip and the
recording for private text, including tool output, before sharing anything.

## Replay without loading weights

```bash
uv run --offline --no-sync python scripts/replay.py take-01.jsonl --speed 2
```

Replay shows thoughts in gray and speech in bold white. The JSONL stores
timed text events. Only the live screen capture preserves the entropy colors
and status bar. For a 30-second excerpt at double speed, trim any opening
silence and the replay banners to leave 15 seconds.
