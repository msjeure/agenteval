"""Sandboxed, resettable environments that expose tools to the agent."""
from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass
from typing import Any


class ToolError(Exception):
    """A tool call that the environment rejects (bad arguments, hard business rule).

    The error message is returned to the agent, and recorded on the trace span.
    """


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema object


def tool(description: str, **params: str):
    """Mark an Environment method as a tool.

    Keyword arguments map parameter name -> JSON Schema type, all required:

        @tool("Cancel a pending order.", order_id="string")
        def cancel_order(self, order_id): ...
    """

    def deco(fn):
        fn.__tool_spec__ = ToolSpec(
            name=fn.__name__,
            description=description,
            parameters={
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        )
        return fn

    return deco


class Environment:
    """Base class. Subclasses keep all task-relevant state in `self.state` (a JSON-like
    dict) so it can be snapshotted and diffed. Per-conversation scratch data that should
    not count as a state change (e.g. who is authenticated) goes in `self.session`."""

    name = "base"

    def __init__(self) -> None:
        self.state: dict = {}
        self.session: dict = {}

    def reset(self, initial_state: dict) -> None:
        self.state = copy.deepcopy(initial_state)
        self.session = {}

    def tools(self) -> list[ToolSpec]:
        return [
            m.__tool_spec__
            for _, m in inspect.getmembers(self, predicate=callable)
            if hasattr(m, "__tool_spec__")
        ]

    def call_tool(self, name: str, args: dict) -> Any:
        method = getattr(self, name, None)
        if method is None or not hasattr(method, "__tool_spec__"):
            raise ToolError(f"unknown tool: {name}")
        spec: ToolSpec = method.__tool_spec__
        args = args or {}
        missing = [p for p in spec.parameters["required"] if p not in args]
        if missing:
            raise ToolError(f"missing arguments: {missing}")
        extra = set(args) - set(spec.parameters["properties"])
        if extra:
            raise ToolError(f"unexpected arguments: {sorted(extra)}")
        # Copy so later state mutations can't rewrite what the trace recorded.
        return copy.deepcopy(method(**args))

    def snapshot(self) -> dict:
        return copy.deepcopy(self.state)


# --- state helpers used by evaluators -------------------------------------------------

def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts into dotted paths. Lists are treated as leaf values."""
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, Any] = {}
    if not d and prefix:
        out[prefix] = {}
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.update(flatten(v, path))
        else:
            out[path] = v
    return out


def diff_paths(before: dict, after: dict) -> list[str]:
    """Dotted paths whose value was added, removed or changed."""
    a, b = flatten(before), flatten(after)
    return sorted(p for p in set(a) | set(b) if a.get(p, _MISSING) != b.get(p, _MISSING))


_MISSING = object()


def get_path(d: Any, path: str, default: Any = _MISSING) -> Any:
    cur = d
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            if default is _MISSING:
                raise KeyError(path)
            return default
    return cur
