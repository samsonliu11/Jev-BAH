from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class UtilityEstimate:
    expected_utility: float
    expected_cost_usd: float
    expected_latency_ms: float
    conservative_lower_utility: float
    conservative_upper_utility: float | None = None


def value_of_computation(action: UtilityEstimate, rag_only: UtilityEstimate, *, cost_weight: float,
                         latency_weight: float) -> tuple[float, float]:
    numbers = (action.expected_utility, action.expected_cost_usd, action.expected_latency_ms,
               action.conservative_lower_utility, rag_only.expected_utility, rag_only.expected_cost_usd,
               rag_only.expected_latency_ms, rag_only.conservative_lower_utility, cost_weight, latency_weight)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
        raise ValueError("finite utility inputs required")
    if min(cost_weight, latency_weight, action.expected_cost_usd, rag_only.expected_cost_usd,
           action.expected_latency_ms, rag_only.expected_latency_ms) < 0:
        raise ValueError("nonnegative utility weights required")
    action_upper = action.expected_utility if action.conservative_upper_utility is None else action.conservative_upper_utility
    rag_upper = rag_only.expected_utility if rag_only.conservative_upper_utility is None else rag_only.conservative_upper_utility
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (action_upper, rag_upper)):
        raise ValueError("finite conservative bounds required")
    if action.conservative_lower_utility > action_upper or rag_only.conservative_lower_utility > rag_upper:
        raise ValueError("invalid conservative interval")
    point = ((action.expected_utility - rag_only.expected_utility)
             - cost_weight * (action.expected_cost_usd - rag_only.expected_cost_usd)
             - latency_weight * (action.expected_latency_ms - rag_only.expected_latency_ms))
    conservative = ((action.conservative_lower_utility - rag_upper)
                    - cost_weight * (action.expected_cost_usd - rag_only.expected_cost_usd)
                    - latency_weight * (action.expected_latency_ms - rag_only.expected_latency_ms))
    return point, conservative

