"""Evaluator interface and registry.

An evaluator takes a Trace (and the Task, if it has ground truth) and returns a Score.
Evaluators that need a Task are skipped on online traces with no matching task, so the
same registry serves offline and online evaluation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ..task import Task
from ..trace import Trace


@dataclass
class Score:
    evaluator: str
    version: str
    passed: bool | None
    reason: str = ""
    gating: bool = True  # gating scores decide whether the trial passes
    skipped: bool = False
    error: bool = False  # the evaluator itself crashed
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Evaluator(ABC):
    name: str = "base"
    version: str = "1"
    requires_task: bool = False

    def __init__(self, gating: bool = True, label: str | None = None):
        self.gating = gating
        self.label = label or self.name

    @abstractmethod
    def evaluate(self, trace: Trace, task: Task | None = None) -> Score: ...

    def score(self, passed: bool | None, reason: str = "", **details) -> Score:
        return Score(
            evaluator=self.label,
            version=self.version,
            passed=passed,
            reason=reason,
            gating=self.gating,
            details=details,
        )

    def skip(self, reason: str) -> Score:
        s = self.score(None, reason)
        s.skipped = True
        return s


_REGISTRY: dict[str, type[Evaluator]] = {}


def register(cls: type[Evaluator]) -> type[Evaluator]:
    _REGISTRY[cls.name] = cls
    return cls


def build_evaluator(spec: dict, context: dict | None = None) -> Evaluator:
    """Build from a dataset spec like {"type": "max_steps", "limit": 20, "gating": false}.

    `context` supplies runtime dependencies (e.g. {"judge_fn": ...}) that can't live
    in a JSON file.
    """
    spec = dict(spec)
    kind = spec.pop("type")
    if kind not in _REGISTRY:
        raise ValueError(f"unknown evaluator type {kind!r}; known: {sorted(_REGISTRY)}")
    cls = _REGISTRY[kind]
    if getattr(cls, "needs_context", None):
        for key in cls.needs_context:
            spec.setdefault(key, (context or {}).get(key))
    return cls(**spec)


def evaluate_trace(
    trace: Trace, evaluators: list[Evaluator], task: Task | None = None
) -> tuple[bool, list[Score]]:
    """Run evaluators on one trace. Returns (passed, scores).

    A trace passes when every gating, non-skipped score passed. An evaluator crash is
    recorded as a failed, error-flagged score so it never silently passes.
    """
    scores = []
    for ev in evaluators:
        if ev.requires_task and task is None:
            scores.append(ev.skip("no task / ground truth for this trace"))
            continue
        try:
            scores.append(ev.evaluate(trace, task))
        except Exception as e:  # noqa: BLE001
            s = ev.score(False, f"evaluator error: {type(e).__name__}: {e}")
            s.error = True
            scores.append(s)
    passed = all(s.passed for s in scores if s.gating and not s.skipped)
    return passed, scores


JudgeFn = Callable[[str], str]
