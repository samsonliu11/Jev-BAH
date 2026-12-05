"""Utility, VOC and routing policies.

Units
  Y       correct selection indicator (0/1)                                  [correct selections]
  C       incremental settled USD of the action                              [USD]
  T       incremental latency of the action                                  [s]
  V       value of one correct selection                                     [USD per correct selection]
  r_t     value of one second of latency                                     [USD per s]
  U_i(π) = Y_i − (C_i + r_t·T_i) / V                                         [correct-selection units]
  VOC(x) = Q_J(x) − Q_R(x) − (ΔC(x) + r_t·ΔT(x)) / V                         [correct-selection units]
Every cost term is converted to USD first and divided by V once: dollars, seconds, tokens and probabilities are never
added directly.

Policies
  B0 ALWAYS_RAG          route RAG on every task
  B1 ALWAYS_JEV          route Jev (H1) on every task
  B2 HEURISTIC           pre-declared, parameter-free: call Jev unless BM25 AND Dense both rank the Hybrid top-1 first
  B3 VOC_MYOPIC          call Jev iff VOC(x) > 0 with out-of-fold point estimates
  B4 VOC_RISK_AWARE      call Jev iff the 10th-percentile bootstrap VOC > 0 AND the budget allows a reservation
  B5 ORACLE              offline only: per-task best observed utility (uses outcomes; never deployable)
The DEPLOYABLE controller (``deployable_decision``) is fail-closed: NOT_CALIBRATED / missing data / budget -> RAG,
unresolved request state -> STOP (reconcile).  B3/B4 above are RESEARCH simulations of what a calibrated controller
would have done, computed out-of-fold on an already-evaluated set (evidence level B).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

ROUTES = ("RAG", "JEV", "STOP")
POLICIES = ("B0_ALWAYS_RAG", "B1_ALWAYS_JEV", "B2_HEURISTIC", "B3_VOC_MYOPIC", "B4_VOC_RISK_AWARE", "B5_ORACLE")
SETTLED_STATES = ("NONE", "SETTLED")


@dataclass(frozen=True)
class UtilityWeights:
    value_usd: float              #v [usd per correct selection]
    latency_usd_per_s: float      #r_t [usd per s]

    def __post_init__(self):
        if not _number(self.value_usd) or self.value_usd <= 0:
            raise ValueError("V must be a positive finite USD value per correct selection")
        if not _number(self.latency_usd_per_s) or self.latency_usd_per_s < 0:
            raise ValueError("r_t must be a nonnegative finite USD per second")


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)   #incl. numpy float64


def _finite(*values) -> None:
    if not all(_number(v) for v in values):
        raise ValueError("finite inputs required")


def task_utility(y: int, cost_usd: float, latency_s: float, w: UtilityWeights) -> float:
    if y not in (0, 1):
        raise ValueError("Y must be 0 or 1")
    _finite(cost_usd, latency_s)
    if cost_usd < 0 or latency_s < 0:
        raise ValueError("cost and latency must be nonnegative")
    return y - (cost_usd + w.latency_usd_per_s * latency_s) / w.value_usd


def voc(q_jev: float, q_rag: float, delta_cost_usd: float, delta_latency_s: float, w: UtilityWeights) -> float:
    _finite(q_jev, q_rag, delta_cost_usd, delta_latency_s)
    if delta_cost_usd < 0:
        raise ValueError("incremental cost must be nonnegative")
    return (q_jev - q_rag) - (delta_cost_usd + w.latency_usd_per_s * delta_latency_s) / w.value_usd


def deployable_decision(*, calibrated: bool, gain: float | None, delta_cost_usd: float | None,
                        delta_latency_s: float | None, w: UtilityWeights, budget_remaining_usd: float,
                        reservation_usd: float, request_state: str = "NONE") -> dict:
    """The only decision function that may ever face a live system.  Every branch is explicit."""
    if request_state not in SETTLED_STATES:
        return {"route": "STOP", "reason": "UNRESOLVED_REQUEST_STATE_RECONCILE_FIRST", "voc": None}
    if not calibrated:
        return {"route": "RAG", "reason": "NOT_CALIBRATED_DEFAULT_RAG", "voc": None}
    if any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in (gain, delta_cost_usd, delta_latency_s)):
        return {"route": "RAG", "reason": "MISSING_ESTIMATE_DEFAULT_RAG", "voc": None}
    if budget_remaining_usd < reservation_usd:
        return {"route": "RAG", "reason": "BUDGET_CANNOT_COVER_RESERVATION", "voc": None}
    value = voc(gain, 0.0, delta_cost_usd, delta_latency_s, w)
    return {"route": "JEV" if value > 0 else "RAG", "reason": "POSITIVE_VOC" if value > 0 else "NONPOSITIVE_VOC",
            "voc": value}


def heuristic_route(features: dict) -> str:
    """B2 (pre-declared, parameter-free; fixed before any outcome was inspected in this study)."""
    return "RAG" if features["bm25_dense_agree_top1"] == 1 else "JEV"
