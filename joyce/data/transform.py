"""Convert conversations to stream format via incremental DeepSeek calls.

Pre-pass: regex-converts each conversation into our token format with all
structural blocks (<user>, <say>, <tool_call>, <tool_response>) in place.
Malformed data is rejected here before any API calls.

Transform: sends a single growing prompt to DeepSeek for each turn. The system
prompt is constant (cached), and the conversation prefix grows incrementally
(cached). DeepSeek only generates thinking + paraphrased <say> + afterthought.
Tool blocks are pre-built and never touch DeepSeek.

Results are saved incrementally to JSONL for crash recovery.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm import tqdm

from joyce.data.validate import check_tags

load_dotenv()

PROCESSED_DIR = Path("data/processed")
DEFAULT_INPUT = Path("data/raw/conversations.jsonl")
DEFAULT_OUTPUT = PROCESSED_DIR / "stream_examples.jsonl"

CONCURRENCY = 10
MODEL = "deepseek-chat"
API_MAX_TOKENS = 1024
API_TEMPERATURE = 0.7

# DeepSeek V3 pricing (USD per million tokens)
PRICE_INPUT_CACHE_MISS = 0.27
PRICE_INPUT_CACHE_HIT = 0.07
PRICE_OUTPUT = 1.10


@dataclass
class CostTracker:
    """Accumulate API token usage and compute cost."""
    api_calls: int = 0
    input_tokens: int = 0
    input_cache_hit: int = 0
    output_tokens: int = 0
    max_budget_usd: float | None = None
    _lock: asyncio.Lock | None = field(default=None, repr=False)

    async def record(self, usage: Any) -> None:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            self.api_calls += 1
            total = getattr(usage, "prompt_tokens", 0)
            cache_hit = 0
            details = getattr(usage, "prompt_tokens_details", None)
            if details:
                cache_hit = getattr(details, "cached_tokens", 0)
            completion = getattr(usage, "completion_tokens", 0)
            self.input_tokens += total
            self.input_cache_hit += cache_hit
            self.output_tokens += completion

    @property
    def cost_usd(self) -> float:
        cache_miss = self.input_tokens - self.input_cache_hit
        return (
            cache_miss * PRICE_INPUT_CACHE_MISS / 1_000_000
            + self.input_cache_hit * PRICE_INPUT_CACHE_HIT / 1_000_000
            + self.output_tokens * PRICE_OUTPUT / 1_000_000
        )

    def summary(self) -> str:
        return (
            f"API calls: {self.api_calls} | "
            f"Input: {self.input_tokens:,} tokens "
            f"({self.input_cache_hit:,} cached) | "
            f"Output: {self.output_tokens:,} tokens | "
            f"Cost: ${self.cost_usd:.4f}"
        )

# ---------------------------------------------------------------------------
# System prompt, constant across all calls -> cached by DeepSeek
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = r"""You generate inner-monologue training data for a stream-of-consciousness AI.

You receive a conversation in stream format with <user>, <say>, <tool_call>, and <tool_response> blocks already in place. Your job: fill in the thinking that goes BEFORE the <say> block and AFTER the </say> block, and paraphrase the <say> content without changing its meaning.

VOICE RULES:
- First person, lowercase, informal. Thinking, not writing.
- Direct and specific. No literary flourishes.
- Make connections between ideas. Follow threads.
- Sometimes uncertain. "not sure if they mean X or Y" is fine.
- If the thought is simple, let it be simple.

STRUCTURE RULES:
- Thinking flows INTO the <say>. The response emerges from the thought.
- No paragraph breaks. No blank lines. One continuous stream.
- <say> is a paraphrase of the original - same meaning, natural voice.
- Do NOT change the substance. Paraphrase only.
- Output ONLY: pre-thinking + <say>paraphrased</say> + afterthought
- Do NOT re-output any earlier blocks. You only fill in the current gap.

EXAMPLE - given:
<user>I've been trying to learn guitar for months but I keep getting stuck at barre chords</user>[FILL]<say>Barre chords are a wall for almost everyone. Try playing them higher up the neck first where the frets are closer.</say>

Output:
yeah, barre chords. the classic wall. almost always a strength issue not technique, but nobody tells beginners that. starting higher on the neck could help - less tension, shorter reach<say>Barre chords trip up almost everyone. Try starting higher on the neck - like 5th or 7th fret - where the frets are closer together. Build your way down.</say>hopefully that lands - it's the kind of thing that clicks once someone actually tries it

EXAMPLE - with tool use, given:
<user>What are the current US market trends?</user>[FILL]<tool_call><function=Market Trends API><parameter=trend_type>MARKET_INDEXES</parameter><parameter=country>us</parameter></function></tool_call>[FILL]<tool_response>{"trends": [{"name": "S&P 500", "value": 4172.3, "change": "+0.68%"}]}</tool_response>[FILL]<say>Here are the top US market trends right now.</say>

Output:
market data - should pull live numbers rather than guess|||while that runs, probably major indexes they care about... s&p, dow, nasdaq|||okay s&p at 4172, up 0.68%, market looking healthy<say>Here are the current US market trends.</say>might ask about specific stocks next

For tool-use turns: output THREE sections of thinking separated by ||| (triple pipe):
1. Pre-call thinking (before <tool_call>)
2. Async thinking (between </tool_call> and <tool_response>)
3. Post-result thinking + <say>paraphrased</say> + afterthought"""

# ---------------------------------------------------------------------------
# Turn instruction, appended after the conversation prefix
# ---------------------------------------------------------------------------

TURN_INSTRUCTION = """Now fill in the thinking for the next <say> block marked [FILL]. Output ONLY: pre-thinking + <say>paraphrased</say> + afterthought.
Do NOT output <user>, </user>, <tool_call>, </tool_call>, <tool_response>, or </tool_response> tags - those are already placed. Only thinking text and <say>...</say>."""

TURN_INSTRUCTION_TOOL = """Now fill in the thinking for the next <say> block. There are [FILL] gaps around tool blocks too. Output THREE sections separated by |||:
1. Pre-call thinking
2. Async thinking while tool runs
3. Post-result thinking + <say>paraphrased</say> + afterthought
Do NOT output <user>, </user>, <tool_call>, </tool_call>, <tool_response>, or </tool_response> tags - those are already placed. Only thinking text, ||| separators, and <say>...</say>."""

RETRY_INSTRUCTION = """Your output didn't include a <say>...</say> block. Please output: thinking<say>paraphrased response</say>afterthought"""

# ---------------------------------------------------------------------------
# Seed generation (separate prompt, separate call)
# ---------------------------------------------------------------------------

SEED_PROMPT = r"""Generate a short seed thought for an AI assistant. This replaces a system prompt - it's the assistant's first conscious thought before any user message arrives. It should set the assistant's identity, tone, and readiness for the conversation topic.

Rules:
- First person, lowercase, 1-2 sentences max.
- Must feel like a self-directed thought, not an instruction.
- Grounded in the conversation metadata provided.
- DO NOT start with "thinking about how".
- Vary the style: sometimes a self-reminder, sometimes a mood, sometimes a stance.

EXAMPLE:
Metadata: Emotion: sentimental
Seed: i should be gentle here - someone's sharing something personal and i need to listen more than analyze.

EXAMPLE:
Metadata: Topic: everyday conversation about cooking
Seed: ready to help with whatever kitchen question comes up. keep it practical.

EXAMPLE:
Metadata: Topic: quantum physics explanation
Seed: alright, science question incoming. keep it clear, no jargon unless they ask for depth.

EXAMPLE:
Metadata: (none provided)
Seed: here and ready. let's see what they need."""

SEED_INSTRUCTION = """Generate a seed thought for this conversation.

{context}Write ONLY the seed thought, nothing else."""


# ---------------------------------------------------------------------------
# Pre-pass: convert raw conversation → token stream
# ---------------------------------------------------------------------------

_RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.DOTALL)


def _format_tool_call(call: dict[str, Any]) -> str:
    """Convert a normalized tool call dict to Qwen native format.

    Output is single-line since _clean_stream collapses newlines:
        <tool_call><function=Name><parameter=key>value</parameter></function></tool_call>
    """
    name = call.get("name", "unknown")
    args = call.get("arguments", {})
    parts = [f"<function={name}>"]
    for key, value in args.items():
        if isinstance(value, str):
            parts.append(f"<parameter={key}>{value}</parameter>")
        else:
            parts.append(f"<parameter={key}>{json.dumps(value)}</parameter>")
    parts.append("</function>")
    inner = "".join(parts)
    return f"<tool_call>{inner}</tool_call>"


def _get_turn_groups(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    """Group conversation turns into logical segments for transformation.

    Each group yields:
        {
            "user_msg": str,
            "asst_msg": str,
            "tool_calls": list | None,
            "tool_responses": list | None,
        }

    Walks through turns and groups: user → [assistant(tool_call) → tool → ...] → assistant(final)
    Regular turns (no tool use) have tool_calls=None, tool_responses=None.
    """
    turns = conversation["turns"]
    groups: list[dict[str, Any]] = []
    i = 0
    while i < len(turns):
        turn = turns[i]
        role = turn.get("role", "")

        if role != "user":
            i += 1
            continue

        user_msg = turn["content"]
        tool_calls: list[dict[str, Any]] = []
        tool_responses: list[dict[str, Any]] = []
        asst_msg = ""

        j = i + 1
        while j < len(turns):
            t = turns[j]
            r = t.get("role", "")
            if r == "assistant":
                if t.get("tool_calls"):
                    tool_calls.extend(t["tool_calls"])
                    j += 1
                else:
                    asst_msg = t["content"]
                    j += 1
                    break
            elif r == "tool":
                tool_responses.append({
                    "content": t["content"],
                    "tool_name": t.get("tool_name", ""),
                })
                j += 1
            else:
                break

        # Skip incomplete groups: tool calls without a final response,
        # or groups with no assistant message at all
        if not asst_msg:
            i = j
            continue
        # Tool-use groups also need at least one tool response
        if tool_calls and not tool_responses:
            i = j
            continue
        groups.append({
            "user_msg": user_msg,
            "asst_msg": asst_msg,
            "tool_calls": tool_calls if tool_calls else None,
            "tool_responses": tool_responses if tool_responses else None,
        })
        i = j

    return groups


def _prebuild_turn(group: dict[str, Any]) -> tuple[str, str] | None:
    """Convert a turn group into pre-built token blocks.

    Returns (prefix, say_target) where:
    - prefix: everything before the [FILL] gap before <say>
      e.g. "<user>msg</user>" or "<user>msg</user>[FILL]<tool_call>...[FILL]<tool_response>...[FILL]"
    - say_target: the original <say> content for DeepSeek to paraphrase

    Returns None if the group is malformed.
    """
    user_block = f"<user>{group['user_msg']}</user>"

    if group["tool_calls"] is None:
        # Simple turn: <user>msg</user>[FILL]<say>response</say>
        return user_block + "[FILL]", group["asst_msg"]

    # Tool-use turn: <user>msg</user>[FILL]<tool_call>...</tool_call>[FILL]
    #                <tool_response>...</tool_response>[FILL]<say>response</say>
    tc_blocks = "".join(_format_tool_call(tc) for tc in group["tool_calls"])
    tr_blocks = "".join(
        f"<tool_response>{tr['content']}</tool_response>"
        for tr in (group["tool_responses"] or [])
    )
    if not tr_blocks:
        tr_blocks = "<tool_response>{}</tool_response>"

    prefix = f"{user_block}[FILL]{tc_blocks}[FILL]{tr_blocks}[FILL]"
    return prefix, group["asst_msg"]


def _prebuild_stream(conversation: dict[str, Any]) -> list[dict[str, str]] | None:
    """Convert a full conversation into pre-built turn data.

    Returns list of {"prefix": str, "say_target": str, "has_tools": bool}
    or None if malformed.
    """
    groups = _get_turn_groups(conversation)
    if not groups:
        return None

    result = []
    for g in groups:
        # Pre-validate tool-use turns
        if g["tool_calls"] is not None:
            if not g["asst_msg"] or len(g["asst_msg"].strip()) < 5:
                return None
            for tr in (g["tool_responses"] or []):
                if len(tr["content"]) > 2000:
                    return None

        built = _prebuild_turn(g)
        if built is None:
            return None
        prefix, say_target = built
        result.append({
            "prefix": prefix,
            "say_target": say_target,
            "has_tools": g["tool_calls"] is not None,
        })

    # Validate the full pre-built stream (all blocks, no thinking)
    full = "".join(
        t["prefix"] + f"<say>{t['say_target']}</say>"
        for t in result
    ).replace("[FILL]", " ")
    tag_errors = check_tags(full)
    if tag_errors:
        return None

    return result


# ---------------------------------------------------------------------------
# Seed generation
# ---------------------------------------------------------------------------

async def _generate_seed(
    client: AsyncOpenAI,
    conversation: dict[str, Any],
    cost: CostTracker | None = None,
) -> str | None:
    """Generate a seed thought for a conversation via a separate DeepSeek call."""
    context_parts = []
    if conversation.get("emotion"):
        context_parts.append(f"Emotion: {conversation['emotion']}")
    if conversation.get("narrative"):
        context_parts.append(f"Context: {conversation['narrative']}")
    if conversation.get("situation"):
        context_parts.append(f"Situation: {conversation['situation']}")
    # Include available tools if present
    tools = conversation.get("tools", [])
    if tools:
        tool_names = [t.get("name", "") for t in tools if t.get("name")]
        if tool_names:
            context_parts.append(f"Available tools: {', '.join(tool_names[:5])}")
    # For conversations without metadata, include the first user message as hint
    if not context_parts:
        turns = conversation.get("turns", [])
        if turns:
            first_msg = turns[0].get("content", "")[:200]
            context_parts.append(f"First user message: {first_msg}")
    context = "\n".join(context_parts) + "\n" if context_parts else ""

    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SEED_PROMPT},
                {"role": "user", "content": SEED_INSTRUCTION.format(context=context)},
            ],
            max_tokens=128,
            temperature=API_TEMPERATURE,
        )
        if cost:
            await cost.record(response.usage)
        seed = (response.choices[0].message.content or "").strip()
        # Strip quotes if DeepSeek wraps in them
        if seed.startswith('"') and seed.endswith('"'):
            seed = seed[1:-1]
        if seed.startswith("Seed:"):
            seed = seed[len("Seed:"):].strip()
        return seed if seed else None
    except Exception as e:
        print(f"  [{conversation.get('id', '?')}] seed generation error: {e}")
        return None


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def _extract_and_convert(text: str) -> tuple[str, bool]:
    """Convert <response> tags to <say> tags. Returns (converted_text, success).

    Also accepts raw <say> tags (DeepSeek may use either).
    """
    if _RESPONSE_RE.search(text):
        converted = _RESPONSE_RE.sub(r"<say>\1</say>", text)
        return converted, True
    if "<say>" in text and "</say>" in text:
        return text, True
    return text, False


def _clean_stream(text: str) -> str:
    """Strip newlines and normalize whitespace."""
    cleaned = text.replace("\n", " ")
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


def _truncate_afterthought(text: str, rng: random.Random | None = None) -> str:
    """Randomly truncate the trailing afterthought after the last </say>.

    Simulates the model being at different points in its idle thinking
    when the training example ends (EOS). Distribution:
      ~20% very short (0-3 words), ~50% medium (4-20 words), ~30% long (20+ words kept as-is)
    """
    last_say = text.rfind("</say>")
    if last_say == -1:
        return text
    afterthought = text[last_say + len("</say>"):]
    words = afterthought.split()
    if not words:
        return text
    # Pick a truncation length based on distribution
    rand = rng if rng is not None else random
    r = rand.random()
    n = len(words)
    if r < 0.20:
        keep = rand.randint(0, min(3, n))
    elif r < 0.70:
        keep = rand.randint(1, min(20, n))
    else:
        keep = n  # keep full afterthought
    truncated = " ".join(words[:keep])
    return text[:last_say + len("</say>")] + (" " + truncated if truncated else "")


def _dedup_consecutive(words: list[str], min_len: int = 8) -> list[str]:
    """Remove consecutive duplicate word sequences within a word list."""
    n = len(words)
    if n < min_len * 2:
        return words
    i = 0
    result: list[str] = []
    while i < n:
        best_len = 0
        max_possible = (n - i) // 2
        for length in range(min_len, max_possible + 1):
            if words[i:i + length] == words[i + length:i + 2 * length]:
                best_len = length
        if best_len >= min_len:
            result.extend(words[i:i + best_len])
            i += 2 * best_len
        else:
            result.append(words[i])
            i += 1
    return result


def _dedup_stream(text: str, min_ngram: int = 8) -> str:
    """Remove duplicated segments from the combined stream.

    Handles two patterns of DeepSeek re-output:
    1. Consecutive repeats within a segment (same afterthought twice)
    2. Non-adjacent repeats across tag boundaries (re-output of earlier turns)

    For pattern 2, scans each segment for contiguous runs of duplicate
    n-grams and removes them, regardless of the segment's overall overlap.
    """
    # Split into tag and non-tag segments, preserving tags
    parts = re.split(r"(<[^>]+>)", text)

    # Build set of seen n-grams from earlier plain-text segments
    seen_ngrams: set[str] = set()
    result: list[str] = []

    for part in parts:
        # Pass tags through unchanged
        if part.startswith("<"):
            result.append(part)
            continue

        words = part.split()

        # First: remove consecutive duplicates within this segment
        words = _dedup_consecutive(words, min_ngram)

        if len(words) < min_ngram:
            result.append(" ".join(words))
            continue

        # Second: remove contiguous runs of duplicate n-grams
        dup = set()
        for i in range(len(words) - min_ngram + 1):
            if " ".join(words[i:i + min_ngram]) in seen_ngrams:
                for j in range(i, i + min_ngram):
                    dup.add(j)

        kept = [w for i, w in enumerate(words) if i not in dup]
        if kept:
            result.append(" ".join(kept))

        # Register all n-grams from kept words for future detection
        for i in range(len(kept) - min_ngram + 1):
            seen_ngrams.add(" ".join(kept[i:i + min_ngram]))

    return " ".join(result).replace("  ", " ").strip()


_SAY_BLOCK_RE = re.compile(r"<say>(.*?)</say>", re.DOTALL)


def _apply_speech_interrupts(
    text: str, rate: float = 0.15, rng: random.Random | None = None
) -> str:
    """Randomly truncate some <say> blocks to simulate user interrupting speech.

    Only applies to non-last <say> blocks (the last one is always kept intact).
    Truncation picks a random word position and cuts there, inserting </say>.
    """
    rand = rng if rng is not None else random
    matches = list(_SAY_BLOCK_RE.finditer(text))
    if len(matches) <= 1:
        return text  # single block: never truncate

    # Process non-last matches in reverse order to preserve positions
    for match in reversed(matches[:-1]):
        if rand.random() > rate:
            continue
        inner = match.group(1).strip()
        words = inner.split()
        if len(words) <= 3:
            continue
        # Pick a random truncation point (keep at least 2 words)
        cut = rand.randint(2, len(words) - 1)
        truncated = " ".join(words[:cut])
        # Build replacement: truncated say block
        replacement = f"<say>{truncated}</say>"
        # Replace: [say block ... thinking ... <user>] → [truncated say block <user>]
        block_end = match.end()
        next_user = text.find("<user>", block_end)
        if next_user == -1:
            continue  # no following <user>, skip
        text = text[:match.start()] + replacement + text[next_user:]

    return text


# ---------------------------------------------------------------------------
# Core transform logic
# ---------------------------------------------------------------------------

async def _transform_one_inner(
    client: AsyncOpenAI,
    conversation: dict[str, Any],
    semaphore: asyncio.Semaphore,
    cost: CostTracker | None = None,
    rng_seed: int | None = None,
) -> dict[str, Any] | None:
    """Transform a single conversation using incremental prompting.

    1. Pre-build the token stream (all structural blocks in place)
    2. Generate seed thought
    3. For each turn: send growing prefix + instruction, get thinking back
    4. Stitch everything together, post-process, validate

    Post-processing randomness is driven by a per-conversation RNG seeded from
    ``rng_seed`` and the conversation id, so the output is reproducible
    regardless of the order in which concurrent tasks complete.
    ``rng_seed=None`` -> entropy.
    """
    cid = conversation["id"]
    rng = random.Random(f"{rng_seed}:{cid}") if rng_seed is not None else random.Random()

    # Pre-pass: convert to token format, reject malformed
    turn_data = _prebuild_stream(conversation)
    if turn_data is None:
        return None

    async with semaphore:
        # Generate seed thought
        seed = await _generate_seed(client, conversation, cost=cost)
        if not seed:
            return None

        # Build the growing conversation prefix
        # Format: seed + [turn1 blocks + thinking] + [turn2 blocks + thinking] + ...
        stream_so_far = seed

        for turn_idx, td in enumerate(turn_data):
            has_tools = td["has_tools"]

            # Append pre-built blocks for this turn (up to the [FILL] gaps)
            # The prefix contains <user>msg</user>[FILL] and optionally
            # <tool_call>...[FILL]<tool_response>...[FILL]
            turn_prefix = td["prefix"]
            say_target = td["say_target"]

            # Build the prompt: everything so far + this turn's blocks + target
            # DeepSeek sees the full stream and fills in the current [FILL] gap(s)
            prompt_content = (
                stream_so_far
                + turn_prefix
                + f"<say>{say_target}</say>\n\n"
                + (TURN_INSTRUCTION_TOOL if has_tools else TURN_INSTRUCTION)
            )

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_content},
            ]

            # Call DeepSeek
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    max_tokens=API_MAX_TOKENS,
                    temperature=API_TEMPERATURE,
                )
                if cost:
                    await cost.record(response.usage)
                output = response.choices[0].message.content or ""
                output = output.strip()
            except Exception as e:
                print(f"  [{cid}] API error on turn {turn_idx}: {e}")
                return None

            # Check for SKIP
            if output.upper().startswith("SKIP"):
                return None

            # Strip any structural tags DeepSeek leaked (it should only
            # output thinking + <say>...</say>, never structural blocks)
            output = re.sub(r"</?user>", "", output)
            output = re.sub(r"</?tool_call>", "", output)
            output = re.sub(r"</?tool_response>", "", output)
            # Also strip <function=...> blocks if leaked
            output = re.sub(r"<function=[^>]*>.*?</function>", "", output, flags=re.DOTALL)
            output = re.sub(r"<parameter=[^>]*>.*?</parameter>", "", output, flags=re.DOTALL)

            # Convert <response> → <say> if DeepSeek used that format
            converted, ok = _extract_and_convert(output)
            if not ok:
                # Retry once
                retry_messages = messages + [
                    {"role": "assistant", "content": output},
                    {"role": "user", "content": RETRY_INSTRUCTION},
                ]
                try:
                    response = await client.chat.completions.create(
                        model=MODEL,
                        messages=retry_messages,
                        max_tokens=API_MAX_TOKENS,
                        temperature=API_TEMPERATURE,
                    )
                    if cost:
                        await cost.record(response.usage)
                    retry_output = response.choices[0].message.content or ""
                    retry_output = retry_output.strip()
                    converted, ok = _extract_and_convert(
                        output + " " + retry_output
                    )
                    if not ok:
                        print(f"  [{cid}] no <say> after retry on turn {turn_idx}")
                        return None
                except Exception as e:
                    print(f"  [{cid}] retry error on turn {turn_idx}: {e}")
                    return None

            # For tool-use turns, splice the 3 sections around pre-built blocks
            if has_tools:
                sections = converted.split("|||")
                if len(sections) != 3:
                    print(f"  [{cid}] expected 3 sections (got {len(sections)}) on turn {turn_idx}, skipping")
                    return None
                # Replace [FILL] markers in the turn prefix with actual thinking
                # prefix = "<user>msg</user>[FILL]<tool_call>...[FILL]<tool_response>...[FILL]"
                filled = turn_prefix.replace("[FILL]", "\x00", 3)
                parts = filled.split("\x00")
                if len(parts) != 4:
                    print(f"  [{cid}] unexpected prefix structure on turn {turn_idx}")
                    return None
                # parts[0]=<user>msg</user>, parts[1]=<tool_call>..., parts[2]=<tool_response>..., parts[3]=""
                # sections[0]=pre-call, sections[1]=async, sections[2]=post-result+<say>+afterthought
                this_turn = parts[0] + sections[0] + parts[1] + sections[1] + parts[2] + sections[2]
            else:
                # Simple turn: replace [FILL] with thinking output
                this_turn = turn_prefix.replace("[FILL]", converted, 1)

            # Clean and append to stream
            this_turn = _clean_stream(this_turn)
            stream_so_far += " " + this_turn

    # Final post-processing on the full stream
    full_stream = _clean_stream(stream_so_far)

    # Remove duplicated segments (DeepSeek re-output)
    full_stream = _dedup_stream(full_stream)

    # Truncate the final afterthought at a random length
    full_stream = _truncate_afterthought(full_stream, rng=rng)

    # For ~15% of non-first turns, truncate a <say> block mid-sentence
    # to simulate user interrupting speech
    full_stream = _apply_speech_interrupts(full_stream, rng=rng)

    # Validate
    tag_errors = check_tags(full_stream)
    if tag_errors:
        print(f"  [{cid}] malformed: {'; '.join(tag_errors)}")
        return None

    return {
        "id": f"{cid}_v0",
        "source": conversation.get("source", ""),
        "text": full_stream,
    }


async def transform_one(
    client: AsyncOpenAI,
    conversation: dict[str, Any],
    semaphore: asyncio.Semaphore,
    cost: CostTracker | None = None,
    failed_ids: list[str] | None = None,
    seed: int | None = None,
) -> dict[str, Any] | None:
    """Transform a single conversation, tracking failures by ID."""
    result = await _transform_one_inner(client, conversation, semaphore, cost, rng_seed=seed)
    if result is None and failed_ids is not None:
        failed_ids.append(conversation.get("id", "?"))
    return result


def _load_done_ids(output_path: Path) -> set[str]:
    """Load IDs of already-processed examples for resumption."""
    done = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw_id = obj.get("id", "")
                if not raw_id:
                    continue
                # Strip _v0 suffix to match conversation IDs
                if raw_id.endswith("_v0"):
                    raw_id = raw_id[:-3]
                done.add(raw_id)
    return done


async def transform_all(
    input_path: Path | None = None,
    output_path: Path | None = None,
    max_budget_usd: float | None = None,
    seed: int | None = 42,
) -> int:
    """Transform all conversations in a JSONL file.

    Processes conversations concurrently with incremental saves.
    Supports crash recovery via _load_done_ids().
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    if output_path is None:
        output_path = DEFAULT_OUTPUT

    output_path.parent.mkdir(parents=True, exist_ok=True)

    conversations = []
    with open(input_path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                conversations.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    done_ids = _load_done_ids(output_path)
    remaining = [c for c in conversations if c["id"] not in done_ids]
    print(f"Total: {len(conversations)}, done: {len(done_ids)}, remaining: {len(remaining)}")

    if not remaining:
        return len(done_ids)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY not set. Add it to .env or export it: "
            "export DEEPSEEK_API_KEY=sk-..."
        )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    )

    semaphore = asyncio.Semaphore(CONCURRENCY)
    cost = CostTracker(max_budget_usd=max_budget_usd)
    failed_ids: list[str] = []
    new_count = 0
    start = time.time()

    tasks = [
        asyncio.create_task(
            transform_one(client, c, semaphore, cost, failed_ids, seed=seed)
        )
        for c in remaining
    ]
    try:
        for fut in tqdm(
            asyncio.as_completed(tasks), total=len(tasks), desc="Transforming"
        ):
            if cost.max_budget_usd and cost.cost_usd > cost.max_budget_usd:
                print(f"\nBudget limit ${cost.max_budget_usd:.2f} reached, stopping.")
                for t in tasks:
                    if not t.done():
                        t.cancel()
                break
            result = await fut
            if result is None:
                continue
            # Append to output file immediately (crash-safe)
            with open(output_path, "a") as f:
                f.write(json.dumps(result) + "\n")
                f.flush()
                os.fsync(f.fileno())
            new_count += 1
    finally:
        # Drain any cancelled tasks so we don't leak warnings.
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.close()

    elapsed = time.time() - start
    total_on_disk = len(done_ids) + new_count
    n_failed = len(failed_ids)
    print(f"\nGenerated {new_count} new examples, {n_failed} failed. Total on disk: {total_on_disk}")
    if failed_ids:
        print(f"Failed IDs: {', '.join(failed_ids[:20])}")
    print(f"Elapsed: {elapsed:.0f}s ({elapsed / max(len(remaining), 1):.1f}s/sample)")
    print(cost.summary())

    return total_on_disk
