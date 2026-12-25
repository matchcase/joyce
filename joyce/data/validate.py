"""Validate generated stream-format examples.

Checks structural correctness, duplication detection, and basic quality
heuristics. Outputs detailed stats.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_INPUT = Path("data/processed/stream_examples.jsonl")

# Tag patterns
_TAG_RE = re.compile(
    r"(<user>|</user>|<say>|</say>"
    r"|<tool_call>|</tool_call>|<tool_response>|</tool_response>"
    r"|<tools>|</tools>)"
)
_TAG_STRINGS = frozenset({
    "<user>", "</user>", "<say>", "</say>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<tools>", "</tools>",
})


@dataclass
class ValidationResult:
    id: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _parse_tags(text: str) -> list[str]:
    """Extract ordered list of tags from stream text."""
    return _TAG_RE.findall(text)


def check_tags(text: str) -> list[str]:
    """Quick regex-based check that all open tags are properly closed.

    Returns a list of error strings (empty list means all tags balanced).
    Checks:
      - Every <user> has a matching </user>
      - Every <say> has a matching </say>
      - Every <tool_call> has a matching </tool_call>
      - Every <tool_response> has a matching </tool_response>
      - No close tag without a prior opener
    """
    errors: list[str] = []
    tags = _parse_tags(text)

    if not tags:
        errors.append("No tags found")
        return errors

    user_depth = 0
    say_depth = 0
    tool_call_depth = 0
    tool_response_depth = 0
    tools_depth = 0

    for tag in tags:
        if tag == "<user>":
            user_depth += 1
        elif tag == "</user>":
            if user_depth <= 0:
                errors.append("</user> without matching <user>")
            else:
                user_depth -= 1
        elif tag == "<say>":
            say_depth += 1
        elif tag == "</say>":
            if say_depth <= 0:
                errors.append("</say> without matching <say>")
            else:
                say_depth -= 1
        elif tag == "<tool_call>":
            tool_call_depth += 1
        elif tag == "</tool_call>":
            if tool_call_depth <= 0:
                errors.append("</tool_call> without matching <tool_call>")
            else:
                tool_call_depth -= 1
        elif tag == "<tool_response>":
            tool_response_depth += 1
        elif tag == "</tool_response>":
            if tool_response_depth <= 0:
                errors.append("</tool_response> without matching <tool_response>")
            else:
                tool_response_depth -= 1
        elif tag == "<tools>":
            tools_depth += 1
        elif tag == "</tools>":
            if tools_depth <= 0:
                errors.append("</tools> without matching <tools>")
            else:
                tools_depth -= 1
    if user_depth > 0:
        errors.append(f"Unclosed <user> tag ({user_depth} unclosed)")
    if say_depth > 0:
        errors.append(f"Unclosed <say> tag ({say_depth} unclosed)")
    if tool_call_depth > 0:
        errors.append(f"Unclosed <tool_call> tag ({tool_call_depth} unclosed)")
    if tool_response_depth > 0:
        errors.append(f"Unclosed <tool_response> tag ({tool_response_depth} unclosed)")
    if tools_depth > 0:
        errors.append(f"Unclosed <tools> tag ({tools_depth} unclosed)")

    return errors


# N-gram size for duplication detection (8 words = ~40 chars, catches re-output)
_DUP_NGRAM_SIZE = 8


def check_duplication(text: str) -> list[str]:
    """Detect likely duplication in a stream example via n-gram overlap.

    Strips <user>...</user> content (harness-injected, not generated),
    then checks for repeated 8-word n-grams in the remaining text
    (thinking + say content). O(n) in text length.

    Returns a list of warning strings (empty = clean).
    """
    # Strip user and tool_response blocks; their content is injected, not generated
    stripped = re.sub(r"<user>.*?</user>", " ", text, flags=re.DOTALL)
    stripped = re.sub(r"<tool_response>.*?</tool_response>", " ", stripped, flags=re.DOTALL)
    stripped = _TAG_RE.sub(" ", stripped)
    words = stripped.split()

    if len(words) < _DUP_NGRAM_SIZE * 2:
        return []

    # Build n-grams and find duplicates
    seen: dict[str, int] = {}  # ngram -> first occurrence index
    duplicates: list[tuple[str, int, int]] = []

    for i in range(len(words) - _DUP_NGRAM_SIZE + 1):
        ngram = " ".join(words[i:i + _DUP_NGRAM_SIZE])
        if ngram in seen:
            # Only report if positions are far apart (not overlapping)
            if i - seen[ngram] >= _DUP_NGRAM_SIZE:
                duplicates.append((ngram, seen[ngram], i))
        else:
            seen[ngram] = i

    if not duplicates:
        return []

    # Collapse overlapping duplicate regions into a single warning
    # by counting total unique duplicate n-gram positions
    dup_positions: set[int] = set()
    for _, first, second in duplicates:
        dup_positions.update(range(first, first + _DUP_NGRAM_SIZE))
        dup_positions.update(range(second, second + _DUP_NGRAM_SIZE))

    sample = duplicates[0][0]
    return [
        f"Duplicated content (~{len(dup_positions)} words involved): "
        f"\"{sample}...\""
    ]


def validate_structure(example: dict[str, Any]) -> ValidationResult:
    """Validate structural correctness of a single example."""
    eid = example.get("id", "unknown")
    text = example.get("text", "")
    result = ValidationResult(id=eid, valid=True)

    if not text.strip():
        result.valid = False
        result.errors.append("Empty text")
        return result

    tags = _parse_tags(text)
    if not tags:
        result.valid = False
        result.errors.append("No special tags found")
        return result

    # Check for seed thought before first <user>
    first_tag_pos = text.find(tags[0]) if tags else -1
    if first_tag_pos >= 0:
        pre_tag_text = text[:first_tag_pos].strip()
        if not pre_tag_text and tags[0] == "<user>":
            result.warnings.append("No seed thought before first <user>")

    # Check tag nesting
    in_user = False
    in_say = False
    in_tool_call = False
    in_tool_response = False
    in_tools = False
    for tag in tags:
        if tag == "<user>":
            if in_user:
                result.valid = False
                result.errors.append("Nested <user> tags")
            if in_say:
                result.valid = False
                result.errors.append("<user> inside <say>")
            in_user = True
        elif tag == "</user>":
            if not in_user:
                result.valid = False
                result.errors.append("</user> without matching <user>")
            in_user = False
        elif tag == "<say>":
            if in_say:
                result.valid = False
                result.errors.append("Nested <say> tags")
            if in_user:
                result.valid = False
                result.errors.append("<say> inside <user>")
            in_say = True
        elif tag == "</say>":
            if not in_say:
                result.valid = False
                result.errors.append("</say> without matching <say>")
            in_say = False
        elif tag == "<tool_call>":
            if in_tool_call:
                result.valid = False
                result.errors.append("Nested <tool_call> tags")
            if in_user:
                result.valid = False
                result.errors.append("<tool_call> inside <user>")
            in_tool_call = True
        elif tag == "</tool_call>":
            if not in_tool_call:
                result.valid = False
                result.errors.append("</tool_call> without matching <tool_call>")
            in_tool_call = False
        elif tag == "<tool_response>":
            if in_tool_response:
                result.valid = False
                result.errors.append("Nested <tool_response> tags")
            if in_user:
                result.valid = False
                result.errors.append("<tool_response> inside <user>")
            in_tool_response = True
        elif tag == "</tool_response>":
            if not in_tool_response:
                result.valid = False
                result.errors.append("</tool_response> without matching <tool_response>")
            in_tool_response = False
        elif tag == "<tools>":
            if in_tools:
                result.valid = False
                result.errors.append("Nested <tools> tags")
            in_tools = True
        elif tag == "</tools>":
            if not in_tools:
                result.valid = False
                result.errors.append("</tools> without matching <tools>")
            in_tools = False
    if in_user:
        result.valid = False
        result.errors.append("Unclosed <user> tag")
    if in_say:
        result.valid = False
        result.errors.append("Unclosed <say> tag")
    if in_tool_call:
        result.valid = False
        result.errors.append("Unclosed <tool_call> tag")
    if in_tool_response:
        result.valid = False
        result.errors.append("Unclosed <tool_response> tag")
    if in_tools:
        result.valid = False
        result.errors.append("Unclosed <tools> tag")

    return result


def validate_quality(example: dict[str, Any]) -> list[str]:
    """Run quality heuristics, return list of warnings."""
    warnings = []
    text = example.get("text", "")

    # Check for content between tags (inner monologue shouldn't be empty)
    segments = _TAG_RE.split(text)
    non_tag_segments = [s for s in segments if s and s not in _TAG_STRINGS]
    non_empty = [s for s in non_tag_segments if s.strip()]
    if len(non_empty) < 2:
        warnings.append("Very little non-tag content (minimal monologue)")

    # Check for very long text (possibly garbled)
    if len(text) > 10000:
        warnings.append("Unusually long example (>10k chars)")

    # Check for DeepSeek re-output duplication (uses 8-word n-gram overlap)
    warnings.extend(check_duplication(text))

    return warnings


@dataclass
class ValidationReport:
    total: int = 0
    passed: int = 0
    failed: int = 0
    warnings_count: int = 0
    errors_summary: dict[str, int] = field(default_factory=dict)
    avg_length: float = 0.0
    failed_ids: list[str] = field(default_factory=list)

    def print_report(self) -> None:
        print(f"\n{'='*60}")
        print("Validation Report")
        print(f"{'='*60}")
        print(f"Total examples:    {self.total}")
        print(f"Passed:            {self.passed} ({self.passed/max(self.total,1)*100:.1f}%)")
        print(f"Failed:            {self.failed} ({self.failed/max(self.total,1)*100:.1f}%)")
        print(f"With warnings:     {self.warnings_count}")
        print(f"Avg length (chars): {self.avg_length:.0f}")

        if self.errors_summary:
            print("\nTop Errors:")
            for err, count in sorted(self.errors_summary.items(),
                                     key=lambda x: -x[1])[:10]:
                print(f"  {count:4d}x  {err}")

        if self.failed_ids[:5]:
            print(f"\nSample failed IDs: {', '.join(self.failed_ids[:5])}")
        print(f"{'='*60}\n")


def validate_all(
    input_path: Path | None = None,
    remove_invalid: bool = False,
) -> ValidationReport:
    """Validate all examples in a JSONL file.

    If remove_invalid is True, rewrites the file without invalid examples.
    """
    if input_path is None:
        input_path = DEFAULT_INPUT

    examples = []
    with open(input_path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # skip corrupt lines from mid-write crashes

    report = ValidationReport()
    report.total = len(examples)
    total_len = 0
    valid_examples = []

    for example in examples:
        result = validate_structure(example)
        quality_warnings = validate_quality(example)
        result.warnings.extend(quality_warnings)

        total_len += len(example.get("text", ""))

        if result.valid:
            report.passed += 1
            valid_examples.append(example)
        else:
            report.failed += 1
            report.failed_ids.append(result.id)
            for err in result.errors:
                report.errors_summary[err] = report.errors_summary.get(err, 0) + 1

        if result.warnings:
            report.warnings_count += 1

    report.avg_length = total_len / max(report.total, 1)

    if remove_invalid and report.failed > 0:
        tmp_path = input_path.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            for example in valid_examples:
                f.write(json.dumps(example) + "\n")
        tmp_path.replace(input_path)
        print(f"Removed {report.failed} invalid examples, "
              f"{len(valid_examples)} remaining.")

    report.print_report()
    return report


if __name__ == "__main__":
    validate_all()
