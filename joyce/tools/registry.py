"""Tool registry for Joyce inference: dispatch tool calls to real implementations.

Tools are registered as simple callables that take a dict of parameters and
return a JSON-serializable result. The registry parses the model's XML-format
tool call, dispatches to the right function, and returns a JSON string.

Built-in tools:
  - math_eval: evaluate a mathematical expression
  - current_time: return the current date/time
"""

from __future__ import annotations

import ast
import asyncio
import datetime
import json
import operator
import re
from collections.abc import Callable
from typing import Any

ToolFunc = Callable[[dict[str, str]], Any]

# Function and parameter names can contain spaces and punctuation
# (e.g. "<function=Market Trends API>"); match anything up to '>'.
_FUNC_PATTERN = re.compile(
    r"<function=([^>]+?)>(.*?)</function>",
    re.DOTALL,
)
_PARAM_PATTERN = re.compile(
    r"<parameter=([^>]+?)>(.*?)</parameter>",
    re.DOTALL,
)


class ToolRegistry:
    """Registry mapping tool names to callable implementations."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolFunc] = {}

    def register(self, name: str, func: ToolFunc) -> None:
        self._tools[name] = func

    def has_tools(self) -> bool:
        return len(self._tools) > 0

    def dispatch(self, tool_call_text: str) -> str:
        """Parse a tool call XML string and dispatch to the registered handler.

        Returns a JSON string suitable for injection as <tool_response>...</tool_response>.
        Synchronous; if the tool blocks (e.g. HTTP I/O), the caller's event
        loop blocks too. Async callers should use ``dispatch_async``.
        """
        match = _FUNC_PATTERN.search(tool_call_text)
        if not match:
            return json.dumps({"error": f"malformed tool call: {tool_call_text[:100]}"})

        func_name = match.group(1)
        param_text = match.group(2)

        if func_name not in self._tools:
            available = list(self._tools.keys())
            return json.dumps({"error": f"unknown tool: {func_name}", "available": available})

        params: dict[str, str] = {}
        for pm in _PARAM_PATTERN.finditer(param_text):
            params[pm.group(1)] = pm.group(2).strip()

        try:
            result = self._tools[func_name](params)
            return json.dumps(result)
        except Exception as e:
            return json.dumps({"error": f"{type(e).__name__}: {e}"})

    async def dispatch_async(self, tool_call_text: str) -> str:
        """Async wrapper around dispatch() that offloads the tool call to a
        worker thread so a blocking handler (HTTP, subprocess, slow CPU work)
        doesn't freeze the harness's event loop. Tools themselves stay
        synchronous; registration API is unchanged.
        """
        return await asyncio.to_thread(self.dispatch, tool_call_text)

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())


# --- Built-in tools ---

_MATH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_MATH_EXPR_LIMIT = 200


def _eval_math_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"non-numeric literal: {node.value!r}")
    if isinstance(node, ast.BinOp):
        op = _MATH_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"operator not allowed: {type(node.op).__name__}")
        return op(_eval_math_node(node.left), _eval_math_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _MATH_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"operator not allowed: {type(node.op).__name__}")
        return op(_eval_math_node(node.operand))
    raise ValueError(f"node not allowed: {type(node).__name__}")


def _math_eval(params: dict[str, str]) -> Any:
    """Evaluate a mathematical expression with a node-type whitelist.

    Accepts +, -, *, /, //, %, parentheses, and unary +/-. Rejects
    exponentiation, attribute access, calls, names, and anything else.
    """
    expr = params.get("expression", "")
    if not expr:
        return {"error": "missing 'expression' parameter"}
    if len(expr) > _MATH_EXPR_LIMIT:
        return {"error": f"expression too long (>{_MATH_EXPR_LIMIT} chars)"}
    try:
        tree = ast.parse(expr, mode="eval")
        return {"result": _eval_math_node(tree.body)}
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as e:
        return {"error": f"eval failed: {type(e).__name__}: {e}"}


def _current_time(params: dict[str, str]) -> Any:
    """Return the current date and time."""
    now = datetime.datetime.now()
    return {
        "datetime": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
    }


def create_default_registry() -> ToolRegistry:
    """Create a registry with the built-in safe tools."""
    reg = ToolRegistry()
    reg.register("math_eval", _math_eval)
    reg.register("current_time", _current_time)
    return reg
