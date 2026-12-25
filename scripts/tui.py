"""Full-screen TUI chat interface for Joyce with real-time streaming output.

Uses prompt_toolkit's Application API for a proper full-screen layout:
  - Scrolling output area with scrollbar margin
  - Status bar showing state, tok/s, token count
  - Framed input area pinned at the bottom

  Thinking tokens  -> dim sage
  <say> content    -> warm cream, bold
  Turn boundaries  -> styled horizontal rules
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import re
from pathlib import Path

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.input.vt100_parser import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (
    BufferControl,
    FormattedTextControl,
    HSplit,
    Layout,
    Window,
)
from prompt_toolkit.layout.containers import VSplit
from prompt_toolkit.layout.dimension import D
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame

from joyce.inference.harness import GenerationConfig, StreamHarness

# Map kitty keyboard protocol Shift+Enter (CSI 13;2u) to F20 as proxy key
ANSI_SEQUENCES["\x1b[13;2u"] = Keys.F20

# Matches runs of 2+ pipe/box-drawing vertical characters (tokenizer artifacts)
_STRAY_PIPES = re.compile(r"[|│]{2,}")

# ── Dark indigo / teal / warm-white theme ─────────────────────────────────────
STYLE = Style.from_dict({
    # Output
    "thinking":             "#5c7a6f",
    "say":                  "#e8dcc8 bold",
    "system":               "#4a5568",
    "separator":            "#2d3748",
    "user-msg":             "#c4a7e7 bold",

    # Status bar
    "status-bar":           "bg:#1a1a2e #5c6370",
    "status-thinking":      "bg:#1a1a2e #e5c07b",
    "status-speaking":      "bg:#1a1a2e #98c379 bold",
    "status-idle":          "bg:#1a1a2e #5c6370",
    "status-value":         "bg:#1a1a2e #abb2bf",

    # Input frame
    "frame.border":         "#2d4f4f",
    "input-label":          "#7fb5b5 bold",

    # Welcome
    "welcome-title":        "#7fb5b5 bold",
    "welcome-sub":          "#5c6370",

    # Scrollbar
    "scrollbar.background": "bg:#0f0f1a",
    "scrollbar.button":     "bg:#2d4f4f",
    "scrollbar.arrow":      "#2d4f4f",
})


def _lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> str:
    """Linear interpolate between two RGB colors, return hex string."""
    r = int(c1[0] + (c2[0] - c1[0]) * t)
    g = int(c1[1] + (c2[1] - c1[1]) * t)
    b = int(c1[2] + (c2[2] - c1[2]) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


# 16-bin entropy gradients: index 0 = certain, index 15 = maximum uncertainty
# Thinking: sage green -> soft purple
_THINK_GRADIENT = [
    _lerp_color((0x5C, 0x7A, 0x6F), (0x7B, 0x5E, 0xA7), i / 15) for i in range(16)
]
# Say: warm cream -> amber
_SAY_GRADIENT = [
    _lerp_color((0xE8, 0xDC, 0xC8), (0xE5, 0xA8, 0x4B), i / 15) for i in range(16)
]


_FRAGMENT_HISTORY = 4000  # cap retained styled fragments to bound memory


class TUIHarness(StreamHarness):
    """StreamHarness that pushes styled fragments to a prompt_toolkit app."""

    def __init__(self, *args, entropy_viz: bool = False, **kwargs):
        self.app: Application | None = None
        # Bounded ring buffer: oldest fragments drop off as new ones arrive.
        # _line_count and _last_line_chars are updated incrementally so the
        # auto-scroll cursor position is O(1) per refresh.
        self._fragments: collections.deque[tuple[str, str]] = collections.deque(
            maxlen=_FRAGMENT_HISTORY
        )
        self._line_count = 0
        # Chars since the most recent '\n' in the buffer. Used as the cursor
        # column so prompt_toolkit anchors at the *end* of wrapped content
        # (x=0 would anchor at the start of the last logical line, i.e. the
        # top of the wrap block, and bottom rows would scroll off-screen).
        self._last_line_chars = 0
        self._in_say = False
        self.entropy_viz = entropy_viz
        super().__init__(*args, **kwargs)

    def add_fragment(self, style: str, text: str) -> None:
        """Append a styled fragment, maintaining the cached line count."""
        evicted = False
        if len(self._fragments) == self._fragments.maxlen:
            # Deque is at cap; the next append evicts _fragments[0].
            self._line_count -= self._fragments[0][1].count("\n")
            evicted = True
        self._fragments.append((style, text))
        nl_count = text.count("\n")
        self._line_count += nl_count
        if nl_count == 0:
            self._last_line_chars += len(text)
        else:
            self._last_line_chars = len(text) - text.rfind("\n") - 1
        # Eviction can drop chars that were folded into _last_line_chars
        # before the most recent \n in the *current* deque. Recompute by
        # walking back from the tail; the loop exits at the first newline
        # (typically O(1) for Joyce's frequent-newline output).
        if evicted:
            trailing = 0
            for _, t in reversed(self._fragments):
                idx = t.rfind("\n")
                if idx >= 0:
                    trailing += len(t) - idx - 1
                    break
                trailing += len(t)
            self._last_line_chars = trailing

    def _token_style(self, base: str) -> str:
        """Return entropy-colored inline style or class reference."""
        if not self.entropy_viz:
            return f"class:{base}"
        e = self.stats.last_entropy
        bin_idx = min(int(e * 15), 15) if e == e else 0  # NaN guard: NaN != NaN
        if base == "say":
            return f"{_SAY_GRADIENT[bin_idx]} bold"
        return _THINK_GRADIENT[bin_idx]

    def on_token(self, text: str, kind: str) -> None:
        if kind == "control":
            if text == "<say>":
                self._in_say = True
                self.add_fragment("", "\n\n")
            elif text == "</say>":
                self._in_say = False
                self.add_fragment("", "\n\n")
            self._invalidate()
            return

        if kind == "info":
            return  # TUI hides debug/info messages

        if kind == "speaking":
            self.add_fragment(self._token_style("say"), text)
        elif kind == "thinking":
            text = _STRAY_PIPES.sub("", text)
            if not text:
                return
            self.add_fragment(self._token_style("thinking"), text)
        self._invalidate()

    def _invalidate(self) -> None:
        if self.app is not None:
            self.app.invalidate()

    def signal_interrupt(self, user_input: str) -> None:
        super().signal_interrupt(user_input)
        self._in_say = False

    def add_system_message(self, text: str) -> None:
        self.add_fragment("class:system", text)
        self._invalidate()


def _build_app(harness: TUIHarness) -> Application:
    input_buffer = Buffer(multiline=True, name="input")
    kb = KeyBindings()

    # Auto-scroll via cursor position at end of content.
    # (get_vertical_scroll is ignored when wrap_lines=True, so we use
    # cursor position to drive the scroll; prompt_toolkit keeps the
    # cursor visible, effectively auto-scrolling.)
    auto_scroll = [True]

    def _cursor_position() -> Point:
        if not auto_scroll[0]:
            return Point(x=0, y=0)
        return Point(x=harness._last_line_chars, y=harness._line_count)

    output_control = FormattedTextControl(
        text=lambda: list(harness._fragments),
        focusable=False,
        show_cursor=False,
        get_cursor_position=_cursor_position,
    )

    output_window = Window(
        content=output_control,
        wrap_lines=True,
        right_margins=[ScrollbarMargin(display_arrows=False)],
    )

    # ── Status bar ────────────────────────────────────────────────────────────

    def _status_fragments():
        stats = harness.stats
        state = stats.state
        tps = stats.tokens_per_sec
        total = stats.total_tokens

        if state == "thinking":
            state_frag = ("class:status-thinking", " ● thinking... ")
        elif state == "speaking":
            state_frag = ("class:status-speaking", " ● speaking ")
        else:
            state_frag = ("class:status-idle", " ○ idle ")

        return [
            state_frag,
            ("class:status-bar", "│ "),
            ("class:status-value", f"{tps:.1f} tok/s"),
            ("class:status-bar", " │ "),
            ("class:status-value", f"{total} tokens"),
        ]

    status_bar = Window(
        content=FormattedTextControl(text=_status_fragments),
        height=1,
        dont_extend_height=True,
        style="class:status-bar",
    )

    # ── Input area ────────────────────────────────────────────────────────────

    input_window = Window(
        content=BufferControl(buffer=input_buffer, focusable=True),
        height=D(min=1, max=3),
        dont_extend_height=True,
    )

    label_window = Window(
        content=FormattedTextControl([("class:input-label", " ❯ ")]),
        width=3,
        dont_extend_width=True,
        height=D(min=1, max=3),
        dont_extend_height=True,
    )

    input_area = Frame(body=VSplit([label_window, input_window]))

    # ── Layout ────────────────────────────────────────────────────────────────

    layout = Layout(
        HSplit([
            output_window,
            status_bar,
            input_area,
        ]),
        focused_element=input_window,
    )

    gen_task: list[asyncio.Task | None] = [None]

    def _submit_input() -> None:
        text = input_buffer.text.strip()
        input_buffer.reset()
        if not text:
            return

        if text.lower() in ("quit", "exit"):
            if gen_task[0] is not None:
                gen_task[0].cancel()
            app.exit()
            return

        # /personality command: change seed mid-conversation
        if text.startswith("/personality "):
            new_seed = text[len("/personality "):]
            if gen_task[0] is not None:
                gen_task[0].cancel()
                gen_task[0] = None
            harness.inject_seed(new_seed)
            harness.add_system_message(f"\n[seed changed: {new_seed}]\n\n")
            return

        # Re-enable auto-scroll when user sends a message
        auto_scroll[0] = True

        # Turn separator + user message
        harness.add_fragment("class:separator", "\n ─── ")
        harness.add_fragment("class:user-msg", text)
        harness.add_fragment("class:separator", " ───\n\n")
        harness._invalidate()

        if gen_task[0] is None:
            # First message: prepare prompt and start generation
            harness.prepare(text)
            gen_task[0] = app.create_background_task(_run_generation(text))
        else:
            harness.signal_interrupt(text)

    async def _run_generation(first_input: str | None = None) -> None:
        with contextlib.suppress(asyncio.CancelledError):
            word_count = len(first_input.split()) if first_input else 0
            await harness.generate(initial_user_words=word_count)

    # Enter = submit
    @kb.add("enter", eager=True)
    def _handle_enter(event):
        _submit_input()

    # Shift+Enter = newline (kitty protocol via F20 proxy)
    @kb.add("f20", eager=True)
    def _handle_shift_enter(event):
        input_buffer.insert_text("\n")

    # Alt+Enter = newline (fallback for terminals without kitty protocol)
    @kb.add("escape", "enter", eager=True)
    def _handle_alt_enter(event):
        input_buffer.insert_text("\n")

    # Scroll: Shift+PageUp/Down to browse output history
    @kb.add("s-pageup")
    def _handle_scroll_up(event):
        auto_scroll[0] = False

    @kb.add("s-pagedown")
    def _handle_scroll_down(event):
        auto_scroll[0] = True

    @kb.add("c-c")
    def _handle_ctrl_c(event):
        if input_buffer.text:
            input_buffer.reset()
        else:
            if gen_task[0] is not None:
                gen_task[0].cancel()
            event.app.exit()

    @kb.add("c-d")
    def _handle_ctrl_d(event):
        if gen_task[0] is not None:
            gen_task[0].cancel()
        event.app.exit()

    app = Application(
        layout=layout,
        key_bindings=kb,
        style=STYLE,
        full_screen=True,
        refresh_interval=0.5,
    )
    harness.app = app
    return app


async def _main(harness: TUIHarness) -> None:
    # Styled welcome header
    harness.add_fragment("class:welcome-title", "  ◆ Joyce")
    harness.add_fragment("class:welcome-sub", ", continuous thinking\n")
    harness.add_fragment(
        "class:welcome-sub",
        "  Enter to send · Shift+Enter for newline · Ctrl+C to exit\n\n",
    )
    app = _build_app(harness)

    async def _refresh_status() -> None:
        """Periodically refresh the status bar so state/tok-s stay current."""
        while True:
            await asyncio.sleep(0.15)
            app.invalidate()

    app.create_background_task(_refresh_status())
    await app.run_async()


def main() -> None:
    parser = argparse.ArgumentParser(description="Joyce TUI chat")
    parser.add_argument("--model", required=True, help="Path to model directory")
    default_seed = "I am Joyce. I think before I speak, and I always have something on my mind."
    parser.add_argument("--seed", default=default_seed)
    parser.add_argument("--max-think", type=int, default=1024)
    parser.add_argument("--max-say", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--4bit",
        action="store_true",
        dest="load_4bit",
        help="Load in 4-bit quantization (for 8GB VRAM)",
    )
    parser.add_argument(
        "--entropy-viz",
        action="store_true",
        default=False,
        help="Color tokens by entropy (certain->base, uncertain->accent)",
    )
    parser.add_argument(
        "--adaptive-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scale idle delay by input complexity (default: on)",
    )
    parser.add_argument(
        "--record",
        type=str,
        default=None,
        help="Record session to JSONL file (replay with scripts/replay.py)",
    )
    parser.add_argument(
        "--examples",
        type=str,
        nargs="*",
        default=None,
        help="Paths to text files containing few-shot example streams",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        parser.error(f"Model path does not exist: {model_path}")

    # Load few-shot example files
    examples: list[str] = []
    if args.examples:
        for p in args.examples:
            ep = Path(p)
            if not ep.exists():
                parser.error(f"Example file not found: {ep}")
            examples.append(ep.read_text())

    config = GenerationConfig(
        max_think_tokens=args.max_think,
        max_say_tokens=args.max_say,
        adaptive_idle=args.adaptive_idle,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    harness = TUIHarness(
        model_path=str(model_path),
        seed=args.seed,
        config=config,
        load_in_4bit=args.load_4bit,
        examples=examples,
        entropy_viz=args.entropy_viz,
    )

    if args.record:
        harness.start_recording(args.record)

    try:
        asyncio.run(_main(harness))
    finally:
        harness.stop_recording()


if __name__ == "__main__":
    main()
