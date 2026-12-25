"""Stream recorder: captures token events with timestamps for replay.

Records every token event from the generation loop as a JSONL file.
Each line is a JSON object with:
  - ts: float (seconds since recording start)
  - type: "token" | "user" | "system" | "seed_change"
  - kind: "thinking" | "speaking" | "control" | "info" (for token events)
  - text: str

Replay reads the file back and prints with faithful timing.

C0/C1 control bytes (including ANSI CSI/OSC escapes) are stripped from all
recorded text. Recordings get shared, so we don't want a model-emitted OSC
sequence to set window titles or write to the clipboard when someone replays.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TextIO

# C0 controls (0x00-0x1F except \t \n \r) and C1 controls (0x80-0x9F).
# Strips ESC (0x1B), so all ANSI CSI/OSC sequences are neutralised at source.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def strip_controls(text: str) -> str:
    """Remove C0/C1 control bytes (incl. ESC) so replay can't be weaponised."""
    return _CONTROL_RE.sub("", text)


class StreamRecorder:
    """Records token events to a JSONL file with microsecond timestamps."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file: TextIO | None = None
        self._start_time: float = 0.0

    def start(self) -> None:
        if self._file is not None:
            raise RuntimeError(
                f"StreamRecorder already started (writing to {self.path})."
            )
        if self.path.exists():
            raise FileExistsError(
                f"Recording target {self.path} already exists; refusing to clobber."
            )
        self._file = open(self.path, "w")  # noqa: SIM115
        self._start_time = time.monotonic()
        self._write_event("system", "recording_start", "")

    def stop(self) -> None:
        if self._file is not None:
            self._write_event("system", "recording_end", "")
            self._file.close()
            self._file = None

    def record_token(self, text: str, kind: str) -> None:
        if self._file is not None:
            self._write_event("token", kind, text)

    def record_user(self, text: str) -> None:
        if self._file is not None:
            self._write_event("user", "", text)

    def record_seed_change(self, new_seed: str) -> None:
        if self._file is not None:
            self._write_event("seed_change", "", new_seed)

    def _write_event(self, event_type: str, kind: str, text: str) -> None:
        if self._file is None:
            return
        ts = time.monotonic() - self._start_time
        line = json.dumps({
            "ts": round(ts, 6),
            "type": event_type,
            "kind": kind,
            "text": strip_controls(text),
        })
        self._file.write(line + "\n")
        self._file.flush()

    @property
    def recording(self) -> bool:
        return self._file is not None


def load_recording(path: str | Path) -> list[dict]:
    """Load a JSONL recording file into a list of event dicts."""
    events = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events
