"""Experiment summaries and version-to-version diffs (markdown)."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from .runner import Experiment, TrialResult
from .stats import bootstrap_ci, paired_bootstrap, pass_at_k, pass_hat_k


def per_task(results: list[TrialResult]) -> dict[str, tuple[int, int]]:
    """task_id -> (n trials, n passed). Infra errors are excluded from n."""
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        if r.error:
            continue
        acc[r.task_id][0] += 1
        acc[r.task_id][1] += int(r.passed)
    return {t: (n, c) for t, (n, c) in acc.items()}


def success_rates(exp: Experiment) -> dict[str, float]:
    return {t: c / n for t, (n, c) in per_task(exp.results).items() if n}


def summarize(exp: Experiment) -> dict:
    pt = {t: nc for t, nc in per_task(exp.results).items() if nc[0]}
    k_min = min(n for n, _ in pt.values()) if pt else 0
    rates = [c / n for n, c in pt.values()]
    ks = sorted({1, max(1, k_min // 2), k_min}) if k_min else []
    fail_by_eval = Counter()
    n_scored = Counter()
    for r in exp.results:
        for s in r.scores:
            if s.skipped:
                continue
            n_scored[s.evaluator] += 1
            if not s.passed:
                fail_by_eval[s.evaluator] += 1
    steps = [sum(1 for sp in r.trace.spans if sp.kind in ("tool_call", "agent_message")) for r in exp.results if not r.error]
    return {
        "tool_calls": tool_call_totals(exp.results),
        "name": exp.name,
        "agent_id": exp.meta.get("agent_id"),
        "n_tasks": len(pt),
        "k": k_min,
        "success_rate": mean(rates) if rates else float("nan"),
        "success_ci95": bootstrap_ci(rates),
        "pass_hat_k": {k: mean(pass_hat_k(n, c, k) for n, c in pt.values()) for k in ks},
        "pass_at_k": {k: mean(pass_at_k(n, c, k) for n, c in pt.values()) for k in ks},
        "evaluator_fail_rate": {e: fail_by_eval[e] / n_scored[e] for e in sorted(n_scored)},
        "avg_steps": mean(steps) if steps else float("nan"),
        "infra_errors": sum(1 for r in exp.results if r.error),
        "per_task": pt,
    }


def tool_call_totals(results: list[TrialResult]) -> dict | None:
    """Micro-averaged tool-call accuracy across all trials (pooled counts, not a mean of ratios)."""
    tot = Counter()
    for r in results:
        for sc in r.scores:
            if sc.evaluator == "tool_call_accuracy" and not sc.skipped and "counts" in sc.details:
                tot.update(sc.details["counts"])
    if not tot:
        return None
    selected = tot["correct"] + tot["wrong_args"]
    return {
        **dict(tot),
        "tool_precision": selected / tot["actual"] if tot["actual"] else None,
        "tool_recall": selected / tot["expected"] if tot["expected"] else None,
        "arg_accuracy": tot["correct"] / selected if selected else None,
    }


def _pct(x: float | None) -> str:
    if x is None:
        return "  n/a"
    return f"{100 * x:5.1f}%"


def format_summary(exp: Experiment) -> str:
    s = summarize(exp)
    lo, hi = s["success_ci95"]
    lines = [
        f"## {s['name']}  ({s['agent_id']})",
        "",
        f"- tasks: {s['n_tasks']}, trials per task: {s['k']}, infra errors: {s['infra_errors']}",
        f"- success rate (pass^1): {_pct(s['success_rate'])}   95% CI [{_pct(lo)}, {_pct(hi)}]",
        "- reliability: " + ", ".join(f"pass^{k} {_pct(v)}" for k, v in s["pass_hat_k"].items()),
        "- capability:  " + ", ".join(f"pass@{k} {_pct(v)}" for k, v in s["pass_at_k"].items()),
        f"- avg agent steps: {s['avg_steps']:.1f}",
    ]
    tc = s["tool_calls"]
    if tc:
        lines.append(
            f"- tool calls: selection precision {_pct(tc['tool_precision'])}, recall {_pct(tc['tool_recall'])}, "
            f"arg accuracy {_pct(tc['arg_accuracy'])}  "
            f"(wrong args {tc['wrong_args']}, missing {tc['missing']}, extra {tc['extra']})"
        )
    lines += [
        "",
        "| evaluator | fail rate |",
        "|---|---|",
    ]
    lines += [f"| {e} | {_pct(v)} |" for e, v in s["evaluator_fail_rate"].items()]
    lines += ["", "| task | passed / trials |", "|---|---|"]
    lines += [f"| {t} | {c}/{n} |" for t, (n, c) in sorted(s["per_task"].items())]
    return "\n".join(lines)


def format_compare(base: Experiment, cand: Experiment, threshold: float = 0.2) -> str:
    a, b = success_rates(base), success_rates(cand)
    pb = paired_bootstrap(a, b)
    lo, hi = pb["ci95"]
    verdict = (
        "significant improvement" if lo > 0 else
        "significant regression" if hi < 0 else
        "no significant difference"
    )
    lines = [
        f"## {cand.name} vs {base.name}",
        "",
        f"- shared tasks: {pb['n_tasks']} (better on {pb['n_better']}, worse on {pb['n_worse']})",
        f"- success rate: {_pct(mean(a[t] for t in b if t in a))} -> {_pct(mean(b[t] for t in a if t in b))}",
        f"- paired diff: {100 * pb['mean_diff']:+.1f} pts, 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}], "
        f"p={pb['p_value']:.3f}  => {verdict}",
    ]
    if base.meta.get("dataset_hash") != cand.meta.get("dataset_hash"):
        lines.append("- WARNING: experiments used different dataset versions")
    moved = sorted(((b[t] - a[t], t) for t in set(a) & set(b) if abs(b[t] - a[t]) >= threshold))
    if moved:
        lines += ["", f"| task | {base.name} | {cand.name} | change |", "|---|---|---|---|"]
        lines += [f"| {t} | {_pct(a[t])} | {_pct(b[t])} | {100 * d:+.0f} pts |" for d, t in moved]
    return "\n".join(lines)
