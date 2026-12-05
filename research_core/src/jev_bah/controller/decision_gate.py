from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .calibration import CalibrationBinding


class Action(str, Enum):
    RAG_ONLY = "RAG_ONLY"
    JEV_RERANK = "JEV_RERANK"
    JEV_VERIFY = "JEV_VERIFY"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class GateDecision:
    action: Action
    shadow_action: Action
    active: bool
    reason: str
    conservative_delta_q: float | None


class DecisionGate:
    """Uncalibrated gates cannot change the runtime action."""

    def __init__(self, calibration: CalibrationBinding, *, shadow_only: bool = True):
        self.calibration, self.shadow_only = calibration, shadow_only

    def decide(self, proposed: Action, *, conservative_delta_q: float | None, in_distribution: bool,
               budget_approved: bool) -> GateDecision:
        if not isinstance(proposed, Action):
            raise ValueError("unknown action")
        reasons = []
        if not self.calibration.deployable:
            reasons.append("UNCALIBRATED")
        if not in_distribution:
            reasons.append("OOD")
        if not budget_approved:
            reasons.append("BUDGET_NOT_APPROVED")
        if (conservative_delta_q is None or type(conservative_delta_q) not in (int, float)
                or not math.isfinite(conservative_delta_q) or conservative_delta_q <= 0):
            reasons.append("NONPOSITIVE_CONSERVATIVE_VALUE")
        if self.shadow_only:
            reasons.append("SHADOW_ONLY")
        active = not reasons
        return GateDecision(proposed if active else Action.RAG_ONLY, proposed, active,
                            ";".join(reasons) if reasons else "CALIBRATED_POSITIVE_VALUE", conservative_delta_q)

