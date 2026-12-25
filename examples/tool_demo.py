"""End-to-end tool-calling demo.

Loads a trained Joyce checkpoint and registers four real tools:

  - math_eval     (built-in)  arithmetic via AST whitelist
  - current_time  (built-in)  real wall-clock time
  - wiki_summary  (here)      Wikipedia REST API summary (no auth)
  - define_word   (here)      dictionaryapi.dev definition (no auth)

All four call real code: no mocks, no fixtures.

Three output modes (`--mode`):
  - verbose  (default) Every token streams with color: thinking gray,
             speech bold white, control tags cyan. Tool calls render as
             a yellow prose summary (no JSON) via the on_tool_call hook.
             All harness diagnostics still shown.
  - quiet    Same colors and prose tool summary, but `[prompt: ...]`,
             `[injecting: ...]`, and `[forced ...]` diagnostics suppressed.
  - readable Buffered transcript: thinking and speech aggregated into
             labeled blocks (no ANSI). Tool summary still printed in
             yellow. Pair with `--no-thinking` to hide inner monologue.

Usage:
    uv run python examples/tool_demo.py --4bit
    uv run python examples/tool_demo.py --4bit --mode quiet
    uv run python examples/tool_demo.py --4bit --mode readable --no-thinking
    uv run python examples/tool_demo.py --4bit --prompt "What time is it?"
    uv run python examples/tool_demo.py --4bit --prompt "What is 73649 * 8127?"
    uv run python examples/tool_demo.py --4bit --prompt "Summarize Wikipedia on Ulysses (novel)."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from joyce.inference.harness import GenerationConfig, StreamHarness
from joyce.tools.registry import create_default_registry

_HTTP_TIMEOUT = 6.0
_USER_AGENT = "joyce-tool-demo/0.1 (https://github.com/matchcase/joyce)"


def _http_get_json(url: str) -> object:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:  # noqa: S310 (https only)
        return json.loads(resp.read().decode("utf-8"))


def wiki_summary(params: dict[str, str]) -> dict:
    """Wikipedia REST API page summary."""
    title = params.get("title", "").strip()
    if not title:
        return {"error": "missing 'title' parameter"}
    url = (
        "https://en.wikipedia.org/api/rest_v1/page/summary/"
        + urllib.parse.quote(title.replace(" ", "_"))
    )
    try:
        data = _http_get_json(url)
    except urllib.error.HTTPError as e:
        return {"error": f"http {e.code}: {e.reason}"}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"}
    if not isinstance(data, dict):
        return {"error": "unexpected response shape"}
    return {
        "title": data.get("title"),
        "description": data.get("description"),
        "extract": data.get("extract"),
    }


def define_word(params: dict[str, str]) -> dict:
    """Free English dictionary lookup (dictionaryapi.dev)."""
    word = params.get("word", "").strip().lower()
    if not word:
        return {"error": "missing 'word' parameter"}
    url = "https://api.dictionaryapi.dev/api/v2/entries/en/" + urllib.parse.quote(word)
    try:
        data = _http_get_json(url)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"error": f"word not found: {word}"}
        return {"error": f"http {e.code}: {e.reason}"}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"}
    if not isinstance(data, list) or not data:
        return {"error": f"no entries for {word}"}
    entry = data[0]
    senses = []
    for meaning in entry.get("meanings", [])[:2]:
        pos = meaning.get("partOfSpeech", "")
        for d in meaning.get("definitions", [])[:2]:
            senses.append({"pos": pos, "definition": d.get("definition", "")})
    return {"word": entry.get("word", word), "senses": senses}


SEED = (
    "i'm Joyce. i think continuously and call tools when i need fresh or precise data. "
    "tools available: math_eval(expression), current_time(), "
    "wiki_summary(title), define_word(word)."
)


# --- Diagnostic-string parsers ---------------------------------------------

# Info-kind diagnostics that aren't tool-related (suppressed in quiet/readable).
_NOISE_PREFIXES = ("[prompt:", "[injecting:", "[forced ", "[interrupted ")

# These two come from the harness around each tool call. The hook gives us
# the full untruncated text, so we suppress the truncated info lines and
# render our own yellow prose summary instead.
_TOOL_DIAG_MARKERS = ("[tool call:", "[tool result:", "</tool_call>")

_FUNC_RE = re.compile(r"<function=([^>]+?)>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>]+?)>(.*?)</parameter>", re.DOTALL)


def _truncate(s: str, n: int = 200) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n].rstrip() + "…"


def _fmt_args(params: dict[str, str]) -> str:
    return ", ".join(f'{k}="{v}"' for k, v in params.items())


# Per-tool prose formatters. Each takes the parsed call params dict and the
# parsed result (dict or list). Returns a single human-readable line.

def _fmt_math_eval(params: dict, result) -> str:
    expr = params.get("expression", "?")
    if isinstance(result, dict) and "error" in result:
        return f'evaluated math_eval("{expr}"); error: {result["error"]}'
    val = result.get("result") if isinstance(result, dict) else result
    return f'evaluated math_eval("{expr}") = {val}'


def _fmt_current_time(params: dict, result) -> str:  # noqa: ARG001
    if isinstance(result, dict):
        t = result.get("time", "?")
        d = result.get("date", "?")
        return f"called current_time(): it's {t} on {d}"
    return f"called current_time(): got {result!r}"


def _fmt_wiki_summary(params: dict, result) -> str:
    title = params.get("title", "?")
    if isinstance(result, dict) and "error" in result:
        return f'looked up wiki_summary("{title}"); error: {result["error"]}'
    if isinstance(result, dict):
        extract = result.get("extract") or result.get("description") or ""
        return f'looked up wiki_summary("{title}"): {_truncate(extract, 240)}'
    return f'looked up wiki_summary("{title}"): {result!r}'


def _fmt_define_word(params: dict, result) -> str:
    word = params.get("word", "?")
    if isinstance(result, dict) and "error" in result:
        return f'looked up define_word("{word}"); error: {result["error"]}'
    senses = result.get("senses", []) if isinstance(result, dict) else []
    if not senses:
        return f'looked up define_word("{word}"): no definitions returned'
    parts = [f'{s.get("pos", "?")}: {s.get("definition", "")}' for s in senses[:2]]
    extra = f" (+{len(senses) - 2} more)" if len(senses) > 2 else ""
    return f'looked up define_word("{word}"): {"; ".join(parts)}{extra}'


_FORMATTERS = {
    "math_eval": _fmt_math_eval,
    "current_time": _fmt_current_time,
    "wiki_summary": _fmt_wiki_summary,
    "define_word": _fmt_define_word,
}


def format_tool_event(call_text: str, result_json: str) -> str:
    """Convert a (call XML, result JSON) pair into one prose line."""
    m = _FUNC_RE.search(call_text)
    if not m:
        return f"called malformed tool: {_truncate(call_text, 80)}"
    name = m.group(1).strip()
    params = {k.strip(): v.strip() for k, v in _PARAM_RE.findall(m.group(2))}
    try:
        result = json.loads(result_json)
    except json.JSONDecodeError:
        result = {"raw": result_json}
    formatter = _FORMATTERS.get(name)
    if formatter:
        try:
            return formatter(params, result)
        except Exception as e:  # noqa: BLE001 - prose layer must never crash the demo
            return f'called {name}({_fmt_args(params)}); formatter error: {e}'
    if isinstance(result, dict) and "error" in result:
        return f'called {name}({_fmt_args(params)}); error: {result["error"]}'
    blob = _truncate(json.dumps(result, ensure_ascii=False), 240)
    return f'called {name}({_fmt_args(params)}): {blob}'


# --- Harness variants ------------------------------------------------------

def _is_tool_diagnostic(text: str) -> bool:
    return any(marker in text for marker in _TOOL_DIAG_MARKERS)


class VerboseHarness(StreamHarness):
    """Default mode: every token streams with color, tool summary in yellow prose."""

    def on_token(self, text: str, kind: str) -> None:
        if kind == "info":
            if "\n" in text:
                # Suppress the truncated [tool call:] / [tool result:] lines;
                # the on_tool_call hook prints a full prose summary instead.
                if _is_tool_diagnostic(text):
                    return
                block = text.strip("\n")
                sys.stdout.write(f"\n\033[33m{block}\033[0m\n")
            else:
                # Tool-call body fragment: inline yellow.
                sys.stdout.write(f"\033[33m{text}\033[0m")
        elif kind == "control":
            sys.stdout.write(f"\033[36m{text}\033[0m")
        elif kind == "speaking":
            sys.stdout.write(f"\033[1;37m{text}\033[0m")
        else:
            sys.stdout.write(f"\033[90m{text}\033[0m")
        sys.stdout.flush()

    def on_tool_call(self, call_text: str, result_json: str) -> None:
        msg = format_tool_event(call_text, result_json)
        sys.stdout.write(f"\n\033[33m  → {msg}\033[0m\n")
        sys.stdout.flush()


class QuietHarness(VerboseHarness):
    """Verbose minus the prompt/inject/forced diagnostics."""

    def on_token(self, text: str, kind: str) -> None:
        if kind == "info" and "\n" in text:
            stripped = text.strip()
            if any(stripped.startswith(p) for p in _NOISE_PREFIXES):
                return
        super().on_token(text, kind)


class ReadableHarness(StreamHarness):
    """Buffered transcript. No ANSI on thinking/speech; yellow on tool summary."""

    def __init__(self, *args, show_thinking: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.show_thinking = show_thinking
        self._buf: list[str] = []
        self._buf_kind: str | None = None  # "thinking" | "speaking"

    def _flush(self) -> None:
        if not self._buf:
            return
        text = "".join(self._buf).strip()
        kind = self._buf_kind
        self._buf.clear()
        self._buf_kind = None
        if not text:
            return
        if kind == "thinking" and self.show_thinking:
            sys.stdout.write(f"\n[thinking] {text}\n")
        elif kind == "speaking":
            sys.stdout.write(f"\n[say] {text}\n")
        sys.stdout.flush()

    def on_token(self, text: str, kind: str) -> None:
        if kind == "thinking":
            if self._buf_kind != "thinking":
                self._flush()
                self._buf_kind = "thinking"
            self._buf.append(text)
        elif kind == "speaking":
            if self._buf_kind != "speaking":
                self._flush()
                self._buf_kind = "speaking"
            self._buf.append(text)
        elif kind == "control":
            # Boundary marker: flush whatever was buffered. Tags themselves
            # convey no extra info beyond the [thinking]/[say] block labels.
            self._flush()
        # All info-kind tokens (diagnostics + body fragments) are dropped here;
        # the only tool output we render is the prose summary in on_tool_call.

    def on_tool_call(self, call_text: str, result_json: str) -> None:
        self._flush()
        msg = format_tool_event(call_text, result_json)
        sys.stdout.write(f"\n\033[33m[tool] {msg}\033[0m\n")
        sys.stdout.flush()


# --- Driver ----------------------------------------------------------------

_HARNESS_BY_MODE = {
    "verbose": VerboseHarness,
    "quiet": QuietHarness,
    "readable": ReadableHarness,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Joyce end-to-end tool-calling demo")
    parser.add_argument("--model", default="outputs/joyce-v1-merged",
                        help="Path to merged Joyce checkpoint")
    parser.add_argument("--4bit", dest="load_4bit", action="store_true",
                        help="NF4 quantization (for 8 GB VRAM)")
    parser.add_argument("--prompt", default="Define the word 'petrichor' for me.")
    parser.add_argument("--max-tokens", type=int, default=400,
                        help="Stop after N tokens so the demo terminates")
    parser.add_argument("--mode", choices=list(_HARNESS_BY_MODE), default="verbose",
                        help="Output style (see module docstring)")
    parser.add_argument("--no-thinking", action="store_true",
                        help="In --mode readable, hide [thinking] blocks")
    args = parser.parse_args()

    if not Path(args.model).exists():
        parser.error(f"Model not found: {args.model}")

    registry = create_default_registry()
    registry.register("wiki_summary", wiki_summary)
    registry.register("define_word", define_word)

    config = GenerationConfig(
        max_think_tokens=128,
        max_say_tokens=200,
        temperature=0.7,
    )

    harness_kwargs: dict = dict(
        model_path=args.model,
        seed=SEED,
        config=config,
        load_in_4bit=args.load_4bit,
        tool_registry=registry,
    )
    if args.mode == "readable":
        harness_kwargs["show_thinking"] = not args.no_thinking

    harness = _HARNESS_BY_MODE[args.mode](**harness_kwargs)

    if args.mode == "readable":
        print(f">>> user: {args.prompt}")
    else:
        print(f"\n\033[1;36m>>> user: {args.prompt}\033[0m\n")
    try:
        asyncio.run(harness.start(args.prompt, max_tokens=args.max_tokens))
    except KeyboardInterrupt:
        print("\n[interrupted]")
    print("\n\n--- demo complete ---")


if __name__ == "__main__":
    main()
