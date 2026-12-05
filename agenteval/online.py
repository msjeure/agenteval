"""Online evaluation: score traces that came from production instead of the sandbox.

Same evaluators as offline. Ground-truth checks (requires_task) run only when a trace's
task_id matches a dataset task; policy/trajectory checks run on everything. An adapter
for your tracing system just needs to emit Trace JSON (one per line).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .evaluators import evaluate_trace
from .runner import build_evaluators
from .task import Dataset
from .trace import Trace


def read_traces(path: str | Path) -> list[Trace]:
    """Accepts raw Trace JSON lines, or result rows from an offline run ({"trace": ...})."""
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out.append(Trace.from_dict(d.get("trace", d)))
    return out


def score_traces(traces: list[Trace], dataset: Dataset, use_tasks: bool = False, eval_context: dict | None = None) -> dict:
    tasks = dataset.by_id() if use_tasks else {}
    rows = []
    fails = Counter()
    scored = Counter()
    for tr in traces:
        task = tasks.get(tr.task_id) if tr.task_id else None
        passed, scores = evaluate_trace(tr, build_evaluators(dataset, task, eval_context), task)
        rows.append({"trace_id": tr.trace_id, "passed": passed, "scores": [s.to_dict() for s in scores]})
        for s in scores:
            if not s.skipped:
                scored[s.evaluator] += 1
                fails[s.evaluator] += int(not s.passed)
    return {
        "n_traces": len(traces),
        "pass_rate": sum(r["passed"] for r in rows) / len(rows) if rows else float("nan"),
        "fail_rate_by_evaluator": {e: fails[e] / scored[e] for e in sorted(scored)},
        "rows": rows,
    }
