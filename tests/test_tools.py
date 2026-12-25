"""Tests for joyce.tools.registry: tool dispatch and built-in tools."""

from __future__ import annotations

import asyncio
import json
import time

from joyce.tools.registry import ToolRegistry, create_default_registry


class TestToolRegistry:
    def test_register_and_dispatch(self):
        reg = ToolRegistry()
        reg.register("echo", lambda p: {"echo": p.get("msg", "")})
        call = '<function=echo><parameter=msg>hello</parameter></function>'
        result = json.loads(reg.dispatch(call))
        assert result == {"echo": "hello"}

    def test_unknown_tool(self):
        reg = ToolRegistry()
        result = json.loads(reg.dispatch('<function=nope></function>'))
        assert "error" in result
        assert "unknown tool" in result["error"]

    def test_malformed_call(self):
        reg = ToolRegistry()
        result = json.loads(reg.dispatch("garbage"))
        assert "error" in result
        assert "malformed" in result["error"]

    def test_tool_names(self):
        reg = ToolRegistry()
        reg.register("a", lambda p: None)
        reg.register("b", lambda p: None)
        assert sorted(reg.tool_names()) == ["a", "b"]

    def test_has_tools(self):
        reg = ToolRegistry()
        assert not reg.has_tools()
        reg.register("x", lambda p: None)
        assert reg.has_tools()

    def test_exception_handling(self):
        def bad_tool(p):
            raise ValueError("boom")

        reg = ToolRegistry()
        reg.register("bad", bad_tool)
        result = json.loads(reg.dispatch('<function=bad></function>'))
        assert "error" in result
        assert "boom" in result["error"]

    def test_multi_word_function_name(self):
        reg = ToolRegistry()
        reg.register("Market Trends API", lambda p: {"ok": p.get("country", "")})
        call = (
            '<function=Market Trends API>'
            '<parameter=country>us</parameter></function>'
        )
        result = json.loads(reg.dispatch(call))
        assert result == {"ok": "us"}

    def test_multi_word_parameter_name(self):
        reg = ToolRegistry()
        reg.register("foo", lambda p: dict(p))
        call = (
            '<function=foo>'
            '<parameter=trend type>indexes</parameter></function>'
        )
        result = json.loads(reg.dispatch(call))
        assert result == {"trend type": "indexes"}


class TestBuiltinTools:
    def setup_method(self):
        self.reg = create_default_registry()

    def test_math_eval_basic(self):
        call = '<function=math_eval><parameter=expression>2 + 3</parameter></function>'
        result = json.loads(self.reg.dispatch(call))
        assert result == {"result": 5}

    def test_math_eval_complex(self):
        result = json.loads(
            self.reg.dispatch(
                '<function=math_eval><parameter=expression>3.14 * 2</parameter></function>'
            )
        )
        assert abs(result["result"] - 6.28) < 0.01

    def test_math_eval_unsafe(self):
        result = json.loads(
            self.reg.dispatch(
                '<function=math_eval><parameter=expression>__import__("os")</parameter></function>'
            )
        )
        assert "error" in result

    def test_math_eval_blocks_exponent(self):
        result = json.loads(
            self.reg.dispatch(
                '<function=math_eval><parameter=expression>9**9**9</parameter></function>'
            )
        )
        assert "error" in result

    def test_math_eval_blocks_attribute_access(self):
        result = json.loads(
            self.reg.dispatch(
                '<function=math_eval><parameter=expression>().__class__</parameter></function>'
            )
        )
        assert "error" in result

    def test_math_eval_caps_expression_length(self):
        long_expr = "1+" * 200 + "1"
        call = (
            f'<function=math_eval><parameter=expression>{long_expr}'
            '</parameter></function>'
        )
        result = json.loads(self.reg.dispatch(call))
        assert "error" in result
        assert "too long" in result["error"]

    def test_math_eval_missing_param(self):
        result = json.loads(self.reg.dispatch('<function=math_eval></function>'))
        assert "error" in result

    def test_current_time(self):
        result = json.loads(self.reg.dispatch('<function=current_time></function>'))
        assert "datetime" in result
        assert "date" in result
        assert "time" in result


class TestDispatchAsync:
    """dispatch_async runs the sync tool in a worker thread so blocking
    handlers don't freeze the harness's event loop."""

    def test_async_returns_same_result_as_sync(self):
        reg = ToolRegistry()
        reg.register("echo", lambda p: {"echo": p.get("msg", "")})
        call = '<function=echo><parameter=msg>hi</parameter></function>'
        sync_result = reg.dispatch(call)
        async_result = asyncio.run(reg.dispatch_async(call))
        assert sync_result == async_result

    def test_async_does_not_block_event_loop(self):
        """A 200ms blocking tool must not delay a concurrent 50ms sleep."""
        reg = ToolRegistry()
        reg.register("slow", lambda p: time.sleep(0.2) or {"ok": True})
        call = '<function=slow></function>'

        async def run():
            start = time.monotonic()
            tool_task = asyncio.create_task(reg.dispatch_async(call))
            # While the tool blocks in its worker thread, this sleep
            # must be able to run concurrently on the event loop.
            await asyncio.sleep(0.05)
            mid = time.monotonic() - start
            await tool_task
            total = time.monotonic() - start
            return mid, total

        mid, total = asyncio.run(run())
        assert mid < 0.15, f"event loop was blocked: 50ms sleep took {mid:.3f}s"
        assert total >= 0.2, f"tool finished too fast: {total:.3f}s"
