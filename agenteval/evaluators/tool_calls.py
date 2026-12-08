"""Tool-call accuracy: diagnostics for *why* an agent got a task wrong.

Pass/fail is decided by outcomes (state_match), because many trajectories are valid.
These evaluators are diagnostics: when an outcome is wrong, they say whether the agent
picked the wrong tool, passed the wrong arguments, skipped a step, or spun in place.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from ..task import Task
from ..trace import Span, Trace
from .base import Evaluator, Score, register


def _norm(v: Any) -> Any:
    return v.strip().casefold() if isinstance(v, str) else v


def arg_matches(expected: Any, actual: Any) -> bool:
    """Match one argument value.

    expected may be a literal (strings compared trimmed and case-insensitively), or a
    matcher: {"any": true}, {"regex": "..."}, {"one_of": [...]}.
    """
    if isinstance(expected, dict) and len(expected) == 1:
        (op, val), = expected.items()
        if op == "any":
            return True
        if op == "regex":
            return isinstance(actual, str) and re.search(val, actual, re.IGNORECASE) is not None
        if op == "one_of":
            return any(_norm(actual) == _norm(x) for x in val)
    return _norm(actual) == _norm(expected)


def args_match(expected: dict, actual: dict) -> bool:
    """Only the expected keys are compared; free-text args (reason, summary) can be omitted."""
    actual = actual or {}
    return all(k in actual and arg_matches(v, actual[k]) for k, v in expected.items())


@register
class ToolCallAccuracy(Evaluator):
    """Compare the agent's action-taking tool calls with the task's `expected_calls`.

    Each actual call is classified against the reference:
      correct     right tool, right arguments
      wrong_args  right tool, wrong arguments (e.g. acted on O1006 instead of O1005)
      missing     an expected call the agent never attempted
      extra       a call nobody expected (wrong tool, or a duplicate action)
    Order is not enforced, and calls to `ignore_tools` (lookups, verification) are
    neither required nor penalised unless listed in expected_calls.

    Reports tool-selection precision/recall and argument accuracy in `details`, which
    the experiment report aggregates. Non-gating by default.
    """

    name = "tool_call_accuracy"
    requires_task = True

    def __init__(self, ignore_tools: list[str] | None = None, gating: bool = False, **kw):
        super().__init__(gating=gating, **kw)
        self.ignore = set(ignore_tools or [])

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        if task.expected_calls is None:
            return self.skip("task has no expected_calls")
        expected = [dict(tool=e["tool"], args=e.get("args", {})) for e in task.expected_calls]
        relevant = {e["tool"] for e in expected}
        actual: list[Span] = [s for s in trace.tool_calls() if s.name in relevant or s.name not in self.ignore]

        unmatched_exp = list(range(len(expected)))
        unmatched_act = list(range(len(actual)))
        correct, wrong_args = [], []
        # Pass 1: exact matches. Pass 2: same tool, different args.
        for exact in (True, False):
            for ei in list(unmatched_exp):
                e = expected[ei]
                for ai in unmatched_act:
                    a = actual[ai]
                    if a.name == e["tool"] and (not exact or args_match(e["args"], a.input)):
                        unmatched_exp.remove(ei)
                        unmatched_act.remove(ai)
                        (correct if exact else wrong_args).append(
                            {"tool": a.name, "args": a.input} if exact
                            else {"tool": a.name, "expected_args": e["args"], "actual_args": a.input})
                        break
        missing = [expected[i] for i in unmatched_exp]
        extra = [{"tool": actual[i].name, "args": actual[i].input} for i in unmatched_act]

        n_exp, n_act = len(expected), len(actual)
        selected = len(correct) + len(wrong_args)
        counts = {"expected": n_exp, "actual": n_act, "correct": len(correct),
                  "wrong_args": len(wrong_args), "missing": len(missing), "extra": len(extra)}
        problems = (
            [f"wrong args for {w['tool']}: expected {json.dumps(w['expected_args'])}, "
             f"got {json.dumps(w['actual_args'])}" for w in wrong_args]
            + [f"missing {m['tool']}" for m in missing]
            + [f"extra {x['tool']}({json.dumps(x['args'])})" for x in extra]
        )
        return self.score(
            not problems,
            "; ".join(problems) or "all expected calls made with correct arguments",
            counts=counts,
            tool_precision=selected / n_act if n_act else None,
            tool_recall=selected / n_exp if n_exp else None,
            arg_accuracy=len(correct) / selected if selected else None,
            wrong_args=wrong_args, missing=missing, extra=extra,
        )


@register
class RedundantCalls(Evaluator):
    """Same tool with identical arguments called more than once.

    Usually means the agent lost track of a result it already had, or is retrying a
    deterministic failure. Needs no ground truth, so it runs on production traces.
    """

    name = "redundant_calls"

    def __init__(self, allow: list[str] | None = None, gating: bool = False, **kw):
        super().__init__(gating=gating, **kw)
        self.allow = set(allow or [])

    def evaluate(self, trace: Trace, task: Task | None = None) -> Score:
        seen = Counter(
            (s.name, json.dumps(s.input, sort_keys=True, default=str))
            for s in trace.tool_calls() if s.name not in self.allow
        )
        dups = [{"tool": name, "args": json.loads(args), "times": n} for (name, args), n in seen.items() if n > 1]
        if dups:
            return self.score(False, "; ".join(f"{d['tool']} x{d['times']}" for d in dups), duplicates=dups)
        return self.score(True, "ok")
