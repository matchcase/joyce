"""Replay a recorded Joyce stream with faithful timing.

Reads a JSONL recording (produced by StreamHarness.start_recording()) and
replays it in the terminal with the original timing between tokens.

Usage:
    uv run python scripts/replay.py recording.jsonl
    uv run python scripts/replay.py recording.jsonl --speed 2.0  # 2x speed
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from joyce.inference.recorder import load_recording, strip_controls

STYLES = {
    "speaking": "\033[1;37m",  # bold white
    "thinking": "\033[90m",    # gray
    "control": "",
    "info": "\033[33m",        # yellow
    # Backwards compat with old recordings
    "normal": "\033[1;37m",
    "dim": "\033[90m",
    "hidden": "",
    "tool": "\033[33m",
}
RESET = "\033[0m"


def replay(path: Path, speed: float = 1.0, raw: bool = False) -> None:
    events = load_recording(path)
    if not events:
        print("Empty recording.")
        return

    print(f"\033[90m--- Replaying {path.name} ({len(events)} events, {speed}x speed) ---{RESET}\n")

    prev_ts = 0.0
    for event in events:
        ts = event["ts"]
        etype = event["type"]
        kind = event.get("kind", event.get("style", ""))  # compat with old recordings
        text = event.get("text", "")

        # Wait for the time delta (scaled by speed)
        delta = (ts - prev_ts) / speed
        if delta > 0:
            time.sleep(delta)
        prev_ts = ts

        # Strip control bytes defensively: old recordings from before the
        # recorder started sanitising at write time may carry ANSI escapes.
        text = strip_controls(text)

        if etype == "system":
            continue
        elif etype == "user":
            sys.stdout.write(f"\n\033[1;36mYou: {text}{RESET}\n\n")
        elif etype == "seed_change":
            sys.stdout.write(f"\033[90m[seed: {text}]{RESET}\n")
        elif etype == "token" and (raw or kind not in ("hidden", "control")):
            ansi = STYLES.get(kind, "")
            sys.stdout.write(f"{ansi}{text}{RESET}")
        sys.stdout.flush()

    print(f"\n\n\033[90m--- Replay complete ---{RESET}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a Joyce stream recording")
    parser.add_argument("recording", type=Path, help="Path to .jsonl recording file")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--raw", action="store_true", help="Show hidden tokens too")
    args = parser.parse_args()

    if not args.recording.exists():
        parser.error(f"Recording not found: {args.recording}")

    replay(args.recording, speed=args.speed, raw=args.raw)


if __name__ == "__main__":
    main()
