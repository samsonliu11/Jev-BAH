"""Paired statistics with fixed seeds: bootstrap CIs, exact McNemar, Holm, Pareto front."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

BOOTSTRAP_SEED = 20261123
BOOTSTRAP_RESAMPLES = 10_000


def paired_bootstrap(a, b, *, seed: int = BOOTSTRAP_SEED, resamples: int = BOOTSTRAP_RESAMPLES,
                     alpha: float = 0.05) -> dict:
    """Mean of (a - b) over tasks with a percentile CI from task-level resampling (pairs kept together)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired arrays required")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"n_pairs": int(len(diff)), "mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "resamples": resamples, "seed": seed}


def mcnemar_exact(y_a, y_b) -> dict:
    y_a, y_b = np.asarray(y_a, int), np.asarray(y_b, int)
    a_only, b_only = int(((y_a == 1) & (y_b == 0)).sum()), int(((y_a == 0) & (y_b == 1)).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(a_only, n, 0.5, alternative="two-sided").pvalue)
    return {"a_only": a_only, "b_only": b_only, "discordant": n, "p_value": p}


def holm(p_values: dict) -> dict:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m, adjusted, running = len(items), {}, 0.0
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted


def pareto_front(points: dict) -> dict:
    """points: name -> (cost, accuracy).  Efficient = no other point with cost <= and accuracy >= (one strict)."""
    status = {}
    for name, (cost, acc) in points.items():
        dominated = any((c <= cost and a >= acc) and (c < cost or a > acc)
                        for other, (c, a) in points.items() if other != name)
        status[name] = "DOMINATED" if dominated else "PARETO_EFFICIENT"
    return status
