"""Command line interface.

  agenteval run --agent careful --dataset tasks/retail_v1.json --k 8 --out runs/careful
  agenteval report runs/careful
  agenteval compare runs/sloppy runs/careful
  agenteval score runs/careful/results.jsonl --dataset tasks/retail_v1.json   # online mode
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agents.base import ScriptedUser
from .envs import make_env
from .online import read_traces, score_traces
from .report import format_compare, format_summary
from .runner import load_experiment, run_experiment
from .task import load_dataset


def _agent_factory(spec: str):
    if spec.startswith("anthropic"):
        from .agents.anthropic_agent import DEFAULT_MODEL, AnthropicAgent

        model = spec.split(":", 1)[1] if ":" in spec else DEFAULT_MODEL
        return lambda: AnthropicAgent(model=model)
    from .agents.rule_based import PRESETS, make_rule_agent

    if spec not in PRESETS:
        sys.exit(f"unknown agent {spec!r}; use one of {sorted(PRESETS)} or anthropic[:model]")
    return lambda: make_rule_agent(spec)


def _user_factory(kind: str, model: str | None):
    if kind == "llm":
        from .agents.anthropic_agent import DEFAULT_MODEL, AnthropicUser

        return lambda t: AnthropicUser(t.user["opening"], t.user.get("facts", {}), t.user.get("goal", ""),
                                       model=model or DEFAULT_MODEL)
    return lambda t: ScriptedUser(t.user["opening"], t.user.get("facts", {}))


def _eval_context(judge_model: str | None) -> dict:
    if not judge_model:
        return {}
    from .agents.anthropic_agent import make_anthropic_judge

    return {"judge_fn": make_anthropic_judge(judge_model)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="agenteval")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run an offline experiment")
    r.add_argument("--agent", required=True, help="careful | sloppy | anthropic[:model]")
    r.add_argument("--dataset", required=True)
    r.add_argument("--k", type=int, default=5, help="trials per task")
    r.add_argument("--out", required=True)
    r.add_argument("--name")
    r.add_argument("--user", choices=["scripted", "llm"], default="scripted")
    r.add_argument("--user-model")
    r.add_argument("--judge-model", help="enable llm_judge checks with this Anthropic model")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--tasks", nargs="*", help="only run these task ids")

    rp = sub.add_parser("report", help="summarize an experiment")
    rp.add_argument("run_dir")

    c = sub.add_parser("compare", help="paired comparison: candidate vs baseline")
    c.add_argument("baseline")
    c.add_argument("candidate")

    s = sub.add_parser("score", help="online mode: score existing traces")
    s.add_argument("traces")
    s.add_argument("--dataset", required=True, help="dataset whose global_checks to apply")
    s.add_argument("--with-tasks", action="store_true", help="also run ground-truth checks when task_id matches")
    s.add_argument("--judge-model")
    s.add_argument("--out", help="write per-trace scores as JSONL")

    a = p.parse_args(argv)

    if a.cmd == "run":
        ds = load_dataset(a.dataset)
        exp = run_experiment(
            name=a.name or Path(a.out).name,
            dataset=ds,
            agent_factory=_agent_factory(a.agent),
            env_factory=lambda: make_env(ds.env),
            user_factory=_user_factory(a.user, a.user_model),
            k=a.k,
            out_dir=a.out,
            concurrency=a.concurrency,
            base_seed=a.seed,
            eval_context=_eval_context(a.judge_model),
            task_ids=a.tasks,
        )
        print()
        print(format_summary(exp))
    elif a.cmd == "report":
        print(format_summary(load_experiment(a.run_dir)))
    elif a.cmd == "compare":
        print(format_compare(load_experiment(a.baseline), load_experiment(a.candidate)))
    elif a.cmd == "score":
        ds = load_dataset(a.dataset)
        res = score_traces(read_traces(a.traces), ds, use_tasks=a.with_tasks, eval_context=_eval_context(a.judge_model))
        print(f"traces: {res['n_traces']}, pass rate: {100 * res['pass_rate']:.1f}%")
        for e, v in res["fail_rate_by_evaluator"].items():
            print(f"  {e:32s} fail rate {100 * v:5.1f}%")
        if a.out:
            with open(a.out, "w") as f:
                for row in res["rows"]:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
