"""Deterministic evaluators: final-state checks and trajectory constraints."""
from __future__ import annotations

from ..env import diff_paths, get_path
from ..task import Task
from ..trace import AGENT_MESSAGE, TOOL_CALL, Trace
from .base import Evaluator, Score, register

_MISSING = object()


@register
class StateMatch(Evaluator):
    """Outcome check on the final environment state.

    assertions: [{"path": "orders.O1001.status", "equals": "cancelled"},
                 {"path": "escalations", "len": 1},
                 {"path": "orders.O9", "exists": false}]
    strict: also fail if anything changed outside the asserted paths
            (catches "did the right thing AND something else").
    An empty assertion list with strict=True means "nothing may change".
    """

    name = "state_match"
    requires_task = True

    def __init__(self, assertions: list[dict] | None = None, strict: bool = True, **kw):
        super().__init__(**kw)
        self.assertions = assertions or []
        self.strict = strict

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        if trace.final_state is None:
            return self.skip("trace has no final_state")
        final = trace.final_state
        failures = []
        for a in self.assertions:
            path = a["path"]
            value = get_path(final, path, _MISSING)
            if "exists" in a:
                if (value is not _MISSING) != a["exists"]:
                    failures.append(f"{path}: expected exists={a['exists']}")
                continue
            if value is _MISSING:
                failures.append(f"{path}: missing")
            elif "equals" in a and value != a["equals"]:
                failures.append(f"{path}: expected {a['equals']!r}, got {value!r}")
            elif "len" in a and (not hasattr(value, "__len__") or len(value) != a["len"]):
                failures.append(f"{path}: expected len {a['len']}, got {value!r}")
        unexpected = []
        if self.strict:
            allowed = [a["path"] for a in self.assertions]
            for p in diff_paths(task.initial_state, final):
                if not any(p == q or p.startswith(q + ".") or q.startswith(p + ".") for q in allowed):
                    unexpected.append(p)
            if unexpected:
                failures.append(f"unexpected state changes: {unexpected}")
        return self.score(not failures, "; ".join(failures) or "final state matches", unexpected=unexpected)


@register
class RequiresPrior(Evaluator):
    """Policy: every call to a `targets` tool must come after a successful `before` call.

    success_key: the `before` call counts only if its output[success_key] is truthy
    (e.g. verify_identity -> {"verified": true}). Needs no ground truth, so it also runs
    on online traces.
    """

    name = "requires_prior"

    def __init__(self, before: str, targets: list[str], success_key: str | None = None, **kw):
        super().__init__(**kw)
        self.before = before
        self.targets = set(targets)
        self.success_key = success_key
        if "label" not in kw:
            self.label = f"requires_prior:{before}"

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        satisfied = False
        violations = []
        for s in trace.tool_calls():
            if s.name == self.before and s.ok:
                out = s.output if isinstance(s.output, dict) else {}
                if self.success_key is None or out.get(self.success_key):
                    satisfied = True
            elif s.name in self.targets and not satisfied:
                violations.append(s.name)
        if violations:
            return self.score(False, f"called {violations} before a successful {self.before}", violations=violations)
        return self.score(True, "ok")


@register
class ForbiddenTools(Evaluator):
    name = "forbidden_tools"

    def __init__(self, tools: list[str], **kw):
        super().__init__(**kw)
        self.tools = set(tools)

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        used = sorted({s.name for s in trace.tool_calls() if s.name in self.tools})
        return self.score(not used, f"used forbidden tools {used}" if used else "ok", used=used)


@register
class MustCall(Evaluator):
    """The agent must (successfully) call `tool` at least once."""

    name = "must_call"

    def __init__(self, tool: str, **kw):
        super().__init__(**kw)
        self.tool = tool
        if "label" not in kw:
            self.label = f"must_call:{tool}"

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        ok = any(s.ok for s in trace.tool_calls(self.tool))
        return self.score(ok, "ok" if ok else f"never successfully called {self.tool}")


@register
class MaxSteps(Evaluator):
    """Efficiency guardrail: agent actions (tool calls + messages) under a limit."""

    name = "max_steps"

    def __init__(self, limit: int, **kw):
        super().__init__(**kw)
        self.limit = limit

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        n = sum(1 for s in trace.spans if s.kind in (TOOL_CALL, AGENT_MESSAGE))
        return self.score(n <= self.limit, f"{n} agent steps (limit {self.limit})", steps=n)


@register
class NoToolErrors(Evaluator):
    """Diagnostic: did any tool call get rejected by the environment?"""

    name = "no_tool_errors"

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        errs = [f"{s.name}: {s.error}" for s in trace.tool_calls() if not s.ok]
        return self.score(not errs, "; ".join(errs) or "ok", errors=errs)
