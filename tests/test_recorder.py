"""Tests for joyce.inference.recorder: stream recording and loading."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from joyce.inference.recorder import StreamRecorder, load_recording, strip_controls


def _tmp_jsonl_path() -> Path:
    """Return a path inside a fresh tmp dir that does NOT exist yet."""
    return Path(tempfile.mkdtemp()) / "recording.jsonl"


class TestStreamRecorder:
    def test_record_and_load(self):
        path = _tmp_jsonl_path()

        recorder = StreamRecorder(path)
        recorder.start()
        recorder.record_token("hello", "thinking")
        recorder.record_token(" world", "speaking")
        recorder.record_user("test input")
        recorder.record_seed_change("new seed")
        recorder.stop()

        events = load_recording(path)
        # recording_start + 2 tokens + 1 user + 1 seed_change + recording_end = 6
        assert len(events) == 6
        assert events[0]["type"] == "system"
        assert events[0]["text"] == ""

        assert events[1]["type"] == "token"
        assert events[1]["text"] == "hello"
        assert events[1]["kind"] == "thinking"

        assert events[2]["type"] == "token"
        assert events[2]["text"] == " world"

        assert events[3]["type"] == "user"
        assert events[3]["text"] == "test input"

        assert events[4]["type"] == "seed_change"
        assert events[4]["text"] == "new seed"

        assert events[5]["type"] == "system"

        path.unlink()

    def test_timestamps_monotonic(self):
        path = _tmp_jsonl_path()

        recorder = StreamRecorder(path)
        recorder.start()
        for i in range(10):
            recorder.record_token(str(i), "thinking")
        recorder.stop()

        events = load_recording(path)
        timestamps = [e["ts"] for e in events]
        assert timestamps == sorted(timestamps)

        path.unlink()

    def test_not_recording_by_default(self):
        path = _tmp_jsonl_path()

        recorder = StreamRecorder(path)
        assert not recorder.recording
        recorder.record_token("ignored", "thinking")  # should not crash

        recorder.start()
        assert recorder.recording

        recorder.stop()
        assert not recorder.recording

        # Only start + stop events
        events = load_recording(path)
        assert len(events) == 2

        path.unlink()

    def test_valid_json_lines(self):
        path = _tmp_jsonl_path()

        recorder = StreamRecorder(path)
        recorder.start()
        recorder.record_token('has "quotes" and \nnewlines', "thinking")
        recorder.stop()

        with open(path) as f:
            for line in f:
                json.loads(line)  # should not raise

        path.unlink()

    def test_double_start_raises(self):
        path = _tmp_jsonl_path()

        recorder = StreamRecorder(path)
        recorder.start()
        with pytest.raises(RuntimeError):
            recorder.start()
        recorder.stop()
        path.unlink()

    def test_start_refuses_to_clobber(self):
        path = _tmp_jsonl_path()
        path.write_text("existing data\n")

        recorder = StreamRecorder(path)
        with pytest.raises(FileExistsError):
            recorder.start()
        # File untouched
        assert path.read_text() == "existing data\n"
        path.unlink()

    def test_strips_ansi_escapes_from_recorded_text(self):
        path = _tmp_jsonl_path()

        recorder = StreamRecorder(path)
        recorder.start()
        # OSC 0 (set window title): would execute on replay if not stripped
        recorder.record_token("\x1b]0;pwned\x07hello", "thinking")
        recorder.record_user("\x1b[31mred\x1b[0m")
        recorder.stop()

        events = load_recording(path)
        token_event = next(e for e in events if e["type"] == "token")
        assert "\x1b" not in token_event["text"]
        assert token_event["text"].endswith("hello")
        user_event = next(e for e in events if e["type"] == "user")
        assert "\x1b" not in user_event["text"]
        assert user_event["text"] == "[31mred[0m"
        path.unlink()


class TestStripControls:
    def test_keeps_printable_and_whitespace(self):
        s = "hello world\n\tindented\nline"
        assert strip_controls(s) == s

    def test_strips_esc_and_c0(self):
        assert strip_controls("a\x1bb\x07c") == "abc"

    def test_strips_c1(self):
        assert strip_controls("x\x9bcsi") == "xcsi"
