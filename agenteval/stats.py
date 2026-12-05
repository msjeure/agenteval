"""Reliability statistics for non-deterministic agents.

pass@k  - probability that at least one of k attempts succeeds ("can it ever do it?")
pass^k  - probability that all k attempts succeed ("can I rely on it?"; tau-bench)
Both use unbiased estimators from n >= k trials with c successes.

Uncertainty comes from bootstrapping over *tasks* (the unit we sample from the world),
and version comparisons are *paired* on the same tasks, which is far more sensitive
than comparing two independent means.
"""
from __future__ import annotations

import random
from math import comb
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    return comb(c, k) / comb(n, k)


def bootstrap_ci(values: list[float], iters: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(iters))
    lo = means[int(iters * alpha / 2)]
    hi = means[min(iters - 1, int(iters * (1 - alpha / 2)))]
    return lo, hi


def paired_bootstrap(a: dict[str, float], b: dict[str, float], iters: int = 5000, seed: int = 0) -> dict:
    """Compare per-task metrics of B vs A on their shared tasks.

    Returns mean difference (B - A), 95% CI, and a two-sided bootstrap p-value.
    """
    keys = sorted(set(a) & set(b))
    if not keys:
        raise ValueError("no shared tasks to compare")
    diffs = [b[k] - a[k] for k in keys]
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(mean(rng.choices(diffs, k=n)) for _ in range(iters))
    le0 = sum(1 for x in boots if x <= 0) / iters
    ge0 = sum(1 for x in boots if x >= 0) / iters
    return {
        "n_tasks": n,
        "mean_diff": mean(diffs),
        "ci95": (boots[int(iters * 0.025)], boots[int(iters * 0.975)]),
        "p_value": min(1.0, 2 * min(le0, ge0)),
        "n_better": sum(1 for d in diffs if d > 0),
        "n_worse": sum(1 for d in diffs if d < 0),
    }
