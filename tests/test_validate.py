"""Tests for joyce.data.validate: structural and quality validation.

Token set: <user>, </user>, <say>, </say>, <tool_call>, </tool_call>,
<tool_response>, </tool_response> (no <pause>, no <cut>).
The model thinks continuously; examples end at arbitrary points in thought.
"""

from __future__ import annotations

import json

from joyce.data.validate import (
    check_duplication,
    check_tags,
    validate_all,
    validate_quality,
    validate_structure,
)


class TestStructuralValidation:
    def test_valid_standard_stream(self):
        example = {
            "id": "test_1",
            "text": (
                "I am ready.\n"
                "<user>hello</user>\n"
                "thinking...\n"
                "<say>hi there</say>\n"
                "afterthought"
            ),
        }
        result = validate_structure(example)
        assert result.valid is True
        assert result.errors == []

    def test_valid_multiple_say(self):
        example = {
            "id": "test_2",
            "text": (
                "seed\n"
                "<user>question</user>\n"
                "thinking\n"
                "<say>part 1</say>\n"
                "more thinking\n"
                "<say>part 2</say>\n"
                "trailing thought"
            ),
        }
        result = validate_structure(example)
        assert result.valid is True

    def test_valid_multi_turn(self):
        example = {
            "id": "test_3",
            "text": (
                "seed\n"
                "<user>q1</user>\n"
                "thinking\n"
                "<say>answer 1</say>\n"
                "afterthought\n"
                "<user>q2</user>\n"
                "more thinking\n"
                "<say>answer 2</say>\n"
                "trailing"
            ),
        }
        result = validate_structure(example)
        assert result.valid is True

    def test_valid_speech_interrupt(self):
        """Speech interrupted: </say> immediately before <user> (no thinking gap)."""
        example = {
            "id": "test_4",
            "text": (
                "seed\n"
                "<user>q1</user>\nthinking\n"
                "<say>I think the best</say>"
                "<user>wait no</user>\n"
                "they interrupted me\n"
                "<say>ok different approach</say>\n"
                "afterthought"
            ),
        }
        result = validate_structure(example)
        assert result.valid is True

    def test_unclosed_user_tag(self):
        example = {"id": "test_5", "text": "<user>hello"}
        result = validate_structure(example)
        assert result.valid is False
        assert any("Unclosed <user>" in e for e in result.errors)

    def test_unclosed_say_tag(self):
        example = {"id": "test_6", "text": "<user>q</user>\n<say>answer"}
        result = validate_structure(example)
        assert result.valid is False
        assert any("Unclosed <say>" in e for e in result.errors)

    def test_nested_user_tags(self):
        example = {
            "id": "test_7",
            "text": "<user><user>nested</user></user>",
        }
        result = validate_structure(example)
        assert result.valid is False
        assert any("Nested <user>" in e for e in result.errors)

    def test_nested_say_tags(self):
        example = {
            "id": "test_8",
            "text": "<user>q</user>\n<say><say>nested</say></say>",
        }
        result = validate_structure(example)
        assert result.valid is False
        assert any("Nested <say>" in e for e in result.errors)

    def test_say_inside_user(self):
        example = {
            "id": "test_9",
            "text": "<user><say>bad</say></user>",
        }
        result = validate_structure(example)
        assert result.valid is False
        assert any("<say> inside <user>" in e for e in result.errors)

    def test_empty_text(self):
        example = {"id": "test_10", "text": ""}
        result = validate_structure(example)
        assert result.valid is False
        assert any("Empty text" in e for e in result.errors)

    def test_no_tags(self):
        example = {"id": "test_11", "text": "just plain text"}
        result = validate_structure(example)
        assert result.valid is False
        assert any("No special tags" in e for e in result.errors)

    def test_ends_mid_thought(self):
        """Examples can end mid-thought (no closing tag needed)."""
        example = {
            "id": "test_12",
            "text": (
                "seed\n<user>hello</user>\nthinking\n"
                "<say>response</say>\nwondering about what they"
            ),
        }
        result = validate_structure(example)
        assert result.valid is True

    def test_valid_tool_use_stream(self):
        """Tool-use turn with proper nesting."""
        example = {
            "id": "test_tool_1",
            "text": (
                "seed\n<user>What's the weather?</user>\n"
                "should look that up\n"
                "<tool_call>\n<function=get_weather>\n"
                "<parameter=city>NYC</parameter>\n</function>\n</tool_call>\n"
                "waiting for result\n"
                "<tool_response>{\"temp\": 72}</tool_response>\n"
                "ok nice day\n"
                "<say>It's 72 degrees in NYC.</say>\n"
                "hope that helps"
            ),
        }
        result = validate_structure(example)
        assert result.valid is True
        assert result.errors == []

    def test_unclosed_tool_call(self):
        example = {
            "id": "test_tool_2",
            "text": (
                "seed\n<user>q</user>\n<tool_call>call content"
            ),
        }
        result = validate_structure(example)
        assert result.valid is False
        assert any("Unclosed <tool_call>" in e for e in result.errors)

    def test_unclosed_tool_response(self):
        example = {
            "id": "test_tool_3",
            "text": (
                "seed\n<user>q</user>\n<tool_response>response content"
            ),
        }
        result = validate_structure(example)
        assert result.valid is False
        assert any("Unclosed <tool_response>" in e for e in result.errors)

    def test_nested_tool_call(self):
        example = {
            "id": "test_tool_4",
            "text": (
                "<user>q</user>\n"
                "<tool_call><tool_call>nested</tool_call></tool_call>"
            ),
        }
        result = validate_structure(example)
        assert result.valid is False
        assert any("Nested <tool_call>" in e for e in result.errors)

    def test_tool_call_inside_user(self):
        example = {
            "id": "test_tool_5",
            "text": "<user><tool_call>bad</tool_call></user>",
        }
        result = validate_structure(example)
        assert result.valid is False
        assert any("<tool_call> inside <user>" in e for e in result.errors)


class TestSeedThought:
    def test_seed_thought_present(self):
        example = {
            "id": "test_seed1",
            "text": "I am ready.\n<user>hello</user>\n<say>hi</say>",
        }
        result = validate_structure(example)
        assert not any("seed thought" in w.lower() for w in result.warnings)

    def test_no_seed_thought_warns(self):
        example = {
            "id": "test_seed2",
            "text": "<user>hello</user>\n<say>hi</say>",
        }
        result = validate_structure(example)
        assert any("seed thought" in w.lower() for w in result.warnings)


class TestCheckTags:
    """Regex-based tag closure checker."""

    def test_valid_stream_no_errors(self):
        text = "seed\n<user>hello</user>\nthinking\n<say>hi</say>"
        assert check_tags(text) == []

    def test_unclosed_user(self):
        text = "<user>hello\nthinking\n<say>hi</say>"
        errors = check_tags(text)
        assert any("Unclosed <user>" in e for e in errors)

    def test_unclosed_say(self):
        text = "<user>q</user>\n<say>answer"
        errors = check_tags(text)
        assert any("Unclosed <say>" in e for e in errors)

    def test_extra_close_user(self):
        text = "</user>\n<say>hi</say>"
        errors = check_tags(text)
        assert any("</user> without matching <user>" in e for e in errors)

    def test_extra_close_say(self):
        text = "<user>q</user>\n</say>"
        errors = check_tags(text)
        assert any("</say> without matching <say>" in e for e in errors)

    def test_no_tags(self):
        errors = check_tags("just plain text")
        assert any("No tags found" in e for e in errors)

    def test_valid_multi_turn(self):
        text = (
            "seed\n<user>q1</user>\nthinking\n<say>a1</say>\n"
            "afterthought\n<user>q2</user>\nthinking\n<say>a2</say>\ntrailing"
        )
        assert check_tags(text) == []

    def test_multiple_unclosed(self):
        text = "<user>q<say>answer"
        errors = check_tags(text)
        assert any("Unclosed <user>" in e for e in errors)
        assert any("Unclosed <say>" in e for e in errors)

    def test_valid_tool_use_tags(self):
        text = (
            "seed\n<user>q</user>\nthinking\n"
            "<tool_call>call</tool_call>\nasync\n"
            "<tool_response>result</tool_response>\n"
            "<say>answer</say>"
        )
        assert check_tags(text) == []

    def test_unclosed_tool_call(self):
        text = "<user>q</user>\n<tool_call>call"
        errors = check_tags(text)
        assert any("Unclosed <tool_call>" in e for e in errors)

    def test_unclosed_tool_response(self):
        text = "<user>q</user>\n<tool_response>response"
        errors = check_tags(text)
        assert any("Unclosed <tool_response>" in e for e in errors)

    def test_extra_close_tool_call(self):
        text = "<user>q</user>\n</tool_call>"
        errors = check_tags(text)
        assert any("</tool_call> without matching <tool_call>" in e for e in errors)

    def test_extra_close_tool_response(self):
        text = "<user>q</user>\n</tool_response>"
        errors = check_tags(text)
        assert any("</tool_response> without matching <tool_response>" in e for e in errors)


class TestQualityValidation:
    def test_minimal_content_warns(self):
        example = {"id": "test_q1", "text": "<user></user><say></say>"}
        warnings = validate_quality(example)
        assert any("Very little" in w for w in warnings)

    def test_long_text_warns(self):
        example = {"id": "test_q2", "text": "x " * 6000}
        warnings = validate_quality(example)
        assert any("Unusually long" in w for w in warnings)

    def test_repetition_warns(self):
        repeated = "the quick brown fox jumped over the lazy sleeping dog " * 5
        example = {"id": "test_q3", "text": f"<user>q</user>\n{repeated}<say>a</say>"}
        warnings = validate_quality(example)
        assert any("duplicat" in w.lower() for w in warnings)

    def test_repetition_excludes_user_content(self):
        repeated_user = "the quick brown fox jumped " * 10
        example = {
            "id": "test_q4",
            "text": (
                f"seed\n<user>{repeated_user}</user>\n"
                "unique thinking text here about the question\n"
                "<say>unique answer here</say>\ntrailing thought"
            ),
        }
        warnings = validate_quality(example)
        assert not any("repetition" in w.lower() for w in warnings)


class TestDuplicationDetection:
    """Test n-gram-based duplication detection for DeepSeek re-output."""

    def test_clean_example_no_warnings(self):
        text = (
            "seed thought about the topic at hand today\n"
            "<user>How do I reverse a list?</user>\n"
            "thinking about list reversal methods and approaches\n"
            "<say>You can use list.reverse() or slicing [::-1].</say>\n"
            "wondering if they need more detail about this\n"
            "<user>What about for linked lists?</user>\n"
            "linked lists are different need pointer manipulation\n"
            "<say>For linked lists iterate and swap next pointers.</say>\n"
            "that covers both cases pretty well"
        )
        assert check_duplication(text) == []

    def test_detects_duplicated_content(self):
        """Same long phrase appearing twice in generated content."""
        phrase = (
            "the best approach is to use a recursive algorithm"
            " with memoization for optimal performance in this case"
        )
        text = (
            f"seed thought {phrase}\n"
            "<user>q1</user>\n"
            f"thinking about it {phrase} definitely\n"
            "<say>Use recursion.</say>\ntrailing"
        )
        warnings = check_duplication(text)
        assert any("Duplicated" in w for w in warnings)

    def test_short_content_ignored(self):
        """Short text doesn't have enough words for meaningful detection."""
        text = (
            "seed\n<user>hi</user>\n"
            "thinking\n<say>hello there</say>\ntrailing"
        )
        assert check_duplication(text) == []

    def test_user_content_excluded(self):
        """Duplicate text inside <user> blocks shouldn't trigger."""
        repeated_q = (
            "This is a really long question about Python programming"
            " and data structures that goes on for a while"
        )
        text = (
            "seed thought about things\n"
            f"<user>{repeated_q}</user>\n"
            "unique thinking about the question and its implications\n"
            "<say>unique answer about data structures and algorithms</say>\n"
            "afterthought about what was said\n"
            f"<user>{repeated_q} again</user>\n"
            "different thinking about the followup question here\n"
            "<say>different answer this time around entirely</say>\n"
            "trailing thought about it all"
        )
        assert check_duplication(text) == []

    def test_integrated_via_validate_quality(self):
        """Duplication warnings surface through validate_quality."""
        phrase = (
            "the best approach is to use a recursive algorithm"
            " with memoization for optimal performance in this case"
        )
        example = {
            "id": "test_dup",
            "text": (
                f"seed thought {phrase}\n"
                "<user>q1</user>\n"
                f"thinking {phrase} yes\n"
                "<say>answer</say>\ntrailing"
            ),
        }
        warnings = validate_quality(example)
        assert any("Duplicated" in w for w in warnings)


class TestValidateAllIntegration:
    """End-to-end tests for validate_all with real JSONL files."""

    def test_all_valid(self, tmp_path):
        f = tmp_path / "examples.jsonl"
        examples = [
            {"id": "t1", "text": "seed\n<user>hello</user>\nthinking\n<say>hi</say>\ntrail"},
            {"id": "t2", "text": "seed\n<user>q</user>\nthink\n<say>a</say>\nafter"},
        ]
        f.write_text("\n".join(json.dumps(e) for e in examples) + "\n")
        report = validate_all(f)
        assert report.total == 2
        assert report.passed == 2
        assert report.failed == 0

    def test_removes_invalid(self, tmp_path):
        f = tmp_path / "examples.jsonl"
        good = {"id": "good1", "text": "seed\n<user>q</user>\nthink\n<say>a</say>\ntrail"}
        bad = {"id": "bad1", "text": "<user>unclosed"}
        f.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
        report = validate_all(f, remove_invalid=True)
        assert report.passed == 1
        assert report.failed == 1
        # File should now contain only the good example
        remaining = [json.loads(line) for line in f.read_text().strip().split("\n")]
        assert len(remaining) == 1
        assert remaining[0]["id"] == "good1"

    def test_empty_file(self, tmp_path):
        f = tmp_path / "examples.jsonl"
        f.write_text("")
        report = validate_all(f)
        assert report.total == 0
        assert report.passed == 0
