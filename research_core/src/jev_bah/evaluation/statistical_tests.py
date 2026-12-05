from __future__ import annotations

from scipy.stats import binomtest


def exact_paired_test(a: list[int], b: list[int]) -> dict:
    if len(a) != len(b) or not a:
        raise ValueError("paired observations required")
    gains = sum(x == 1 and y == 0 for x, y in zip(a, b))
    losses = sum(x == 0 and y == 1 for x, y in zip(a, b))
    return {"gains": gains, "losses": losses,
            "p_two_sided": float(binomtest(gains, gains + losses, 0.5).pvalue) if gains + losses else 1.0}
