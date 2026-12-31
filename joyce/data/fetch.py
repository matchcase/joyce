"""Download and normalize source datasets into a common conversation format.

Sources (conversation):
  - OpenAssistant (OpenAssistant/oasst2): real human Q&A, multi-turn
  - WildChat (allenai/WildChat-1M): real user conversations from ChatGPT
  - Capybara (LDJnr/Capybara): deep multi-turn conversations, filtered for boilerplate disclaimers, Apache 2.0

Sources (tool-use):
  - ToolACE (Team-ACE/ToolACE): diverse API tool-calling conversations

Excluded candidates (screened out via boilerplate heuristics and qualitative review):
  - smoltalk: uniform customer-service style with low conversational diversity
  - ultrachat: frequent formulaic disclaimers ("As an AI language model") and list templates
  - empathetic_dialogues: HuggingFace dropped dataset script support; cannot load
  - glaive: low structural diversity in tool-calling trajectories
  - hermes: single-turn only; lacks multi-turn dialogue
  - magpie: tutorial-style formatting with loosely connected follow-up turns

Output: list of dicts with keys {id, source, turns: [{role, content, ...}]}
  Tool-use turns may also include:
    - tool_calls: [{name, arguments}] on assistant turns
    - tool_name: str on tool response turns (role="tool")
    - tools: [{name, description, parameters}] on the conversation dict
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm

RAW_DIR = Path("data/raw")
ROLE_NORMALISE = {
    "human": "user",
    "gpt": "assistant",
    "system": "user",
    "prompter": "user",
    "assistant": "assistant",
    "user": "user",
}

SOURCE_LIMITS = {
    "oasst2": 1500,
    "wildchat": 1500,
    "capybara": 1250,
    "toolace": 750,
}

# Pin a HuggingFace revision per source so an upstream dataset edit can't
# silently change the training mix. SHAs captured 2026-06-24; bump them
# deliberately (and re-fetch) to pick up upstream changes.
DATASET_REVISIONS: dict[str, str] = {
    "OpenAssistant/oasst2": "179dd21fc55192153d94adb0e0ce8f69e222bf75",
    "allenai/WildChat-1M": "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
    "LDJnr/Capybara": "c2bc39ac72f24748f60f5fb55b77e08fb0660ba6",
    "Team-ACE/ToolACE": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
}

MIN_TURNS = 2
MAX_TURNS = 10
MAX_CHARS_PER_TURN = 8192


def _normalise_role(role: str) -> str | None:
    return ROLE_NORMALISE.get(role.lower())


def _valid_conversation(
    turns: list[dict[str, str]], *, strict_alternation: bool = True,
) -> bool:
    """Check a normalized conversation meets our criteria."""
    if not turns or len(turns) < MIN_TURNS or len(turns) > MAX_TURNS:
        return False
    if turns[0]["role"] != "user":
        return False

    prev_role = None
    for turn in turns:
        role = turn["role"]
        if role not in ("user", "assistant"):
            return False
        if strict_alternation and prev_role is not None and role == prev_role:
            return False
        if not strict_alternation and role == "assistant" and prev_role == "assistant":
            return False
        if not turn["content"] or not turn["content"].strip():
            return False
        if len(turn["content"]) > MAX_CHARS_PER_TURN:
            return False
        prev_role = role
    return True


def _is_english(text: str) -> bool:
    """Quick heuristic: mostly ASCII means likely English.

    Threshold set at 0.80 to allow code with emoji/math symbols while
    still rejecting primarily non-Latin text (CJK, Arabic, Cyrillic).
    """
    if not text or len(text) < 10:
        return False
    ascii_count = sum(1 for c in text if ord(c) < 128)
    return ascii_count / len(text) > 0.80


def fetch_oasst2(limit: int) -> list[dict[str, Any]]:
    """Fetch and normalize OpenAssistant conversations.

    OASST2 is a tree structure. We flatten each root→leaf path into a linear
    conversation, keeping only the highest-ranked child at each branch.
    """
    print("Fetching OpenAssistant/oasst2...")
    ds = load_dataset(
        "OpenAssistant/oasst2",
        split="train",
        revision=DATASET_REVISIONS["OpenAssistant/oasst2"],
    )

    by_id: dict[str, dict] = {}
    children: dict[str | None, list[dict]] = {}
    for row in ds:
        mid = row["message_id"]
        pid = row.get("parent_id")
        by_id[mid] = row
        children.setdefault(pid, []).append(row)

    for kids in children.values():
        kids.sort(key=lambda r: (
            999 if r.get("rank") is None else r["rank"],
            r["message_id"],
        ))

    roots = children.get(None, [])
    results = []
    for root in tqdm(roots, desc="OASST2"):
        if len(results) >= limit:
            break
        turns = []
        node = root
        while node:
            role = _normalise_role(node.get("role", ""))
            content = (node.get("text", "") or "").strip()
            if role and content:
                turns.append({"role": role, "content": content})
            kids = children.get(node["message_id"], [])
            node = kids[0] if kids else None

        if not _valid_conversation(turns):
            continue
        lang = root.get("lang", "")
        if lang and lang != "en":
            continue
        if not _is_english(turns[0]["content"]):
            continue
        results.append({
            "id": f"oasst2_{root['message_id'][:8]}",
            "source": "oasst2",
            "turns": turns,
        })
    print(f"  → {len(results)} conversations from OASST2")
    return results


def fetch_wildchat(limit: int) -> list[dict[str, Any]]:
    """Fetch and normalize WildChat conversations.

    Real user conversations from ChatGPT, collected by Allen AI.
    Filters: English only, non-toxic, multi-turn, no "As an AI" openers.
    """
    print("Fetching WildChat...")
    ds = load_dataset(
        "allenai/WildChat-1M",
        split="train",
        streaming=True,
        revision=DATASET_REVISIONS["allenai/WildChat-1M"],
    )
    results = []
    for row in tqdm(ds, desc="wildchat"):
        if len(results) >= limit:
            break
        if row.get("language") != "English":
            continue
        if row.get("toxic"):
            continue
        convos = row.get("conversation", [])
        if len(convos) < MIN_TURNS or len(convos) > MAX_TURNS * 2:
            continue

        turns = []
        for msg in convos:
            role = msg.get("role", "")
            content = msg.get("content", "").strip()
            if role in ("user", "assistant") and content:
                turns.append({"role": role, "content": content})

        if not _valid_conversation(turns):
            continue

        # Skip very short first messages (just "hi", "hello")
        if len(turns[0]["content"]) < 15:
            continue

        # Skip if assistant opens with "As an AI" / "as a language model"
        first_asst = turns[1]["content"][:200].lower()
        if "as an ai" in first_asst or "as a language model" in first_asst:
            continue

        content_hash = hashlib.md5(
            turns[0]["content"].encode(), usedforsecurity=False
        ).hexdigest()[:8]
        results.append({
            "id": f"wildchat_{content_hash}",
            "source": "wildchat",
            "turns": turns,
        })
    print(f"  → {len(results)} conversations from WildChat")
    return results


def fetch_capybara(limit: int) -> list[dict[str, Any]]:
    """Fetch and normalize Capybara conversations.

    Deep multi-turn conversations from curated sources (Airoboros, Know-Logic,
    GPTeacher, etc.), filtered for boilerplate assistant disclaimers. Apache 2.0 license.
    Format: {"conversation": [{"input": "...", "output": "..."}, ...]}
    """
    print("Fetching Capybara...")
    ds = load_dataset(
        "LDJnr/Capybara",
        split="train",
        revision=DATASET_REVISIONS["LDJnr/Capybara"],
    )
    results = []
    for row in tqdm(ds, desc="capybara"):
        if len(results) >= limit:
            break
        convos = row.get("conversation", [])
        if len(convos) < 2:
            continue

        turns = []
        for exchange in convos:
            user_text = (exchange.get("input", "") or "").strip()
            asst_text = (exchange.get("output", "") or "").strip()
            if user_text:
                turns.append({"role": "user", "content": user_text})
            if asst_text:
                turns.append({"role": "assistant", "content": asst_text})

        if not _valid_conversation(turns):
            continue
        if not _is_english(turns[0]["content"]):
            continue

        # Skip if assistant opens with boilerplate AI disclaimers (first 200 chars)
        first_asst = turns[1]["content"][:200].lower()
        if "as an ai" in first_asst or "as a language model" in first_asst:
            continue

        content_hash = hashlib.md5(
            turns[0]["content"].encode(), usedforsecurity=False
        ).hexdigest()[:8]
        results.append({
            "id": f"capybara_{content_hash}",
            "source": "capybara",
            "turns": turns,
        })
    print(f"  → {len(results)} conversations from Capybara")
    return results


def _parse_tool_calls_toolace(text: str) -> list[dict[str, Any]]:
    """Extract tool calls from [FuncName(params)] format (ToolACE style)."""
    calls = []
    # Match [FuncName(args)] or [Func Name API(args)]
    for m in re.finditer(r'\[([^\[\]]+?)\((.*?)\)\]', text):
        func_name = m.group(1).strip()
        args_str = m.group(2).strip()
        args: dict[str, Any] = {}
        for kv in re.finditer(
            r'(\w+)=("[^"]*"|\d+(?:\.\d+)?'
            r'|\[.*?\]|\{.*?\}|True|False)',
            args_str,
        ):
            key = kv.group(1)
            val = kv.group(2)
            try:
                args[key] = json.loads(val)
            except json.JSONDecodeError:
                args[key] = val.strip('"')
        calls.append({"name": func_name, "arguments": args})
    return calls


def _parse_tools_from_system(system_text: str) -> list[dict[str, Any]]:
    """Parse tool/function definitions from a system prompt."""
    tools = []
    # Try to find JSON blocks that look like function definitions
    # Match balanced braces containing "name" and "description"
    brace_depth = 0
    start = None
    for i, c in enumerate(system_text):
        if c == '{':
            if brace_depth == 0:
                start = i
            brace_depth += 1
        elif c == '}':
            brace_depth -= 1
            if brace_depth == 0 and start is not None:
                block = system_text[start:i + 1]
                if '"name"' in block and '"description"' in block:
                    try:
                        parsed = json.loads(block)
                        # Unwrap {"type": "function", "function": {...}}
                        if "function" in parsed:
                            parsed = parsed["function"]
                        tools.append(parsed)
                    except json.JSONDecodeError:
                        pass
                start = None
    return tools


def fetch_toolace(limit: int) -> list[dict[str, Any]]:
    """Fetch and normalize ToolACE function-calling conversations.

    Roles: user, assistant, tool.
    Tool calls: [FuncName(param="value")] format.
    Tool responses: JSON arrays in tool messages.
    """
    print("Fetching ToolACE...")
    ds = load_dataset(
        "Team-ACE/ToolACE",
        split="train",
        streaming=True,
        revision=DATASET_REVISIONS["Team-ACE/ToolACE"],
    )
    results = []
    for row in tqdm(ds, desc="toolace"):
        if len(results) >= limit:
            break
        convos = row.get("conversations", [])
        system_text = row.get("system", "")
        if not convos:
            continue

        tools_raw = _parse_tools_from_system(system_text)

        turns: list[dict[str, Any]] = []
        for msg in convos:
            role_str = msg.get("from", "")
            value = msg.get("value", "").strip()
            if not value:
                continue

            if role_str == "user":
                turns.append({"role": "user", "content": value})
            elif role_str == "assistant":
                tool_calls = _parse_tool_calls_toolace(value)
                if tool_calls:
                    clean = re.sub(
                        r'\[([^\[\]]+?)\(.*?\)\]', '', value,
                    ).strip()
                    if not clean:
                        clean = re.sub(r'\[.*?\]', '', value).strip()
                    turns.append({
                        "role": "assistant",
                        "content": clean if clean else "",
                        "tool_calls": tool_calls,
                    })
                else:
                    turns.append({"role": "assistant", "content": value})
            elif role_str == "tool":
                tool_name = ""
                for t in reversed(turns):
                    if t.get("tool_calls"):
                        tool_name = t["tool_calls"][-1].get("name", "")
                        break
                turns.append({
                    "role": "tool",
                    "content": value,
                    "tool_name": tool_name,
                })

        has_tool_call = any(t.get("tool_calls") for t in turns)
        has_tool_response = any(t["role"] == "tool" for t in turns)
        if not has_tool_call or not has_tool_response:
            continue
        if len(turns) < 3 or len(turns) > MAX_TURNS * 2:
            continue
        if any(len(t.get("content", "")) > MAX_CHARS_PER_TURN for t in turns):
            continue
        if not _is_english(turns[0]["content"]):
            continue

        content_hash = hashlib.md5(
            turns[0]["content"].encode(), usedforsecurity=False
        ).hexdigest()[:8]
        results.append({
            "id": f"toolace_{content_hash}",
            "source": "toolace",
            "tools": tools_raw,
            "turns": turns,
        })
    print(f"  -> {len(results)} conversations from ToolACE")
    return results


def fetch_all(
    output_path: Path | None = None,
    seed: int | None = 42,
) -> list[dict[str, Any]]:
    """Fetch from all sources, shuffle, and save to disk."""
    if seed is not None:
        random.seed(seed)

    fetchers = {
        "oasst2": fetch_oasst2,
        "wildchat": fetch_wildchat,
        "capybara": fetch_capybara,
        "toolace": fetch_toolace,
    }

    all_convos: list[dict[str, Any]] = []
    for name, fetch_fn in fetchers.items():
        try:
            all_convos.extend(fetch_fn(SOURCE_LIMITS[name]))
        except Exception as e:
            # A transient HF outage or a single dataset moving shouldn't throw
            # away the conversations already fetched from other sources.
            print(f"  WARNING: failed to fetch {name}: {e}")

    if not all_convos:
        raise RuntimeError("All dataset fetches failed; no conversations collected.")

    random.shuffle(all_convos)
    print(f"\nTotal: {len(all_convos)} conversations")

    if output_path is None:
        output_path = RAW_DIR / "conversations.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for convo in all_convos:
            f.write(json.dumps(convo) + "\n")
    print(f"Saved to {output_path}")

    return all_convos


if __name__ == "__main__":
    fetch_all()
