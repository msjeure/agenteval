"""Offline experiment runner: tasks x k trials, in parallel, persisted as JSONL."""
from __future__ import annotations

import json
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .agents.base import Agent, UserSimulator
from .env import Environment, ToolError
from .evaluators import Evaluator, Score, build_evaluator, evaluate_trace
from .task import Dataset, Task
from .trace import AGENT_MESSAGE, LLM_CALL, TOOL_CALL, USER_MESSAGE, Span, Trace


@dataclass
class TrialResult:
    task_id: str
    trial: int
    passed: bool
    scores: list[Score]
    trace: Trace
    error: str | None = None  # infrastructure error (agent/sim crashed), not an agent failure

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "trial": self.trial,
            "passed": self.passed,
            "error": self.error,
            "scores": [s.to_dict() for s in self.scores],
            "trace": self.trace.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrialResult":
        return cls(
            task_id=d["task_id"],
            trial=d["trial"],
            passed=d["passed"],
            error=d.get("error"),
            scores=[Score(**s) for s in d["scores"]],
            trace=Trace.from_dict(d["trace"]),
        )


@dataclass
class Experiment:
    name: str
    meta: dict
    results: list[TrialResult] = field(default_factory=list)


def trial_seed(base_seed: int, task_id: str, trial: int) -> int:
    return zlib.crc32(f"{base_seed}:{task_id}:{trial}".encode())


def run_episode(
    task: Task,
    env: Environment,
    agent: Agent,
    user: UserSimulator,
    system_prompt: str,
    seed: int,
    trial: int = 0,
    max_steps: int = 30,
) -> Trace:
    env.reset(task.initial_state)
    agent.reset(env.tools(), system_prompt, seed)
    trace = Trace(task_id=task.id, agent_id=getattr(agent, "agent_id", None), trial=trial)
    trace.metadata["seed"] = seed

    first = user.first_message()
    trace.add(Span(kind=USER_MESSAGE, name="user", output=first, end_time=time.time()))
    history: list[dict] = [{"role": "user", "content": first}]
    end_reason = "max_steps"

    for _ in range(max_steps):
        t0 = time.time()
        turn = agent.step(history)
        if turn.usage:
            trace.add(Span(kind=LLM_CALL, name="agent", start_time=t0, end_time=time.time(), attributes=turn.usage))

        if turn.tool_calls:
            history.append({
                "role": "assistant",
                "content": turn.message,
                "tool_calls": [{"id": tc.id, "name": tc.name, "args": tc.args} for tc in turn.tool_calls],
            })
            for tc in turn.tool_calls:
                span = Span(kind=TOOL_CALL, name=tc.name, input=tc.args)
                try:
                    span.output = env.call_tool(tc.name, tc.args)
                    content, is_error = json.dumps(span.output, default=str), False
                except ToolError as e:
                    span.error = str(e)
                    content, is_error = json.dumps({"error": str(e)}), True
                span.end_time = time.time()
                trace.add(span)
                history.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name,
                                "content": content, "is_error": is_error})
            continue

        msg = turn.message or ""
        history.append({"role": "assistant", "content": msg})
        trace.add(Span(kind=AGENT_MESSAGE, name="agent", output=msg, start_time=t0, end_time=time.time()))
        reply = user.respond(msg)
        if reply is None:
            end_reason = "user_done"
            break
        history.append({"role": "user", "content": reply})
        trace.add(Span(kind=USER_MESSAGE, name="user", output=reply, end_time=time.time()))

    trace.final_state = env.snapshot()
    trace.metadata["end_reason"] = end_reason
    return trace


def build_evaluators(dataset: Dataset, task: Task | None, context: dict | None = None) -> list[Evaluator]:
    specs = list(dataset.global_checks) + (list(task.checks) if task else [])
    return [build_evaluator(s, context) for s in specs]


def run_experiment(
    name: str,
    dataset: Dataset,
    agent_factory: Callable[[], Agent],
    env_factory: Callable[[], Environment],
    user_factory: Callable[[Task], UserSimulator],
    k: int = 5,
    out_dir: str | Path | None = None,
    concurrency: int = 8,
    base_seed: int = 0,
    max_steps: int = 30,
    eval_context: dict | None = None,
    task_ids: list[str] | None = None,
    progress: bool = True,
) -> Experiment:
    tasks = [t for t in dataset.tasks if task_ids is None or t.id in task_ids]
    jobs = [(t, i) for t in tasks for i in range(k)]
    agent_id = getattr(agent_factory(), "agent_id", "unknown")

    def run_one(job: tuple[Task, int]) -> TrialResult:
        task, i = job
        seed = trial_seed(base_seed, task.id, i)
        evaluators = build_evaluators(dataset, task, eval_context)
        try:
            trace = run_episode(task, env_factory(), agent_factory(), user_factory(task),
                                dataset.system_prompt, seed, trial=i, max_steps=max_steps)
        except Exception as e:  # noqa: BLE001
            trace = Trace(task_id=task.id, agent_id=agent_id, trial=i, metadata={"seed": seed})
            return TrialResult(task.id, i, False, [], trace,
                               error=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
        passed, scores = evaluate_trace(trace, evaluators, task)
        return TrialResult(task.id, i, passed, scores, trace)

    results: list[TrialResult] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for n, r in enumerate(pool.map(run_one, jobs), 1):
            results.append(r)
            if progress and (n % max(1, len(jobs) // 10) == 0 or n == len(jobs)):
                print(f"  [{name}] {n}/{len(jobs)} trials", flush=True)

    meta = {
        "name": name,
        "agent_id": agent_id,
        "dataset": dataset.name,
        "dataset_hash": dataset.version_hash,
        "k": k,
        "base_seed": base_seed,
        "n_tasks": len(tasks),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evaluators": sorted({f"{s.evaluator}@v{s.version}" for r in results for s in r.scores}),
    }
    exp = Experiment(name=name, meta=meta, results=results)
    if out_dir:
        save_experiment(exp, out_dir)
    return exp


def save_experiment(exp: Experiment, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(exp.meta, indent=2))
    with open(out / "results.jsonl", "w") as f:
        for r in exp.results:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False, default=str) + "\n")


def load_experiment(path: str | Path) -> Experiment:
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text())
    with open(p / "results.jsonl") as f:
        results = [TrialResult.from_dict(json.loads(line)) for line in f if line.strip()]
    return Experiment(name=meta["name"], meta=meta, results=results)
