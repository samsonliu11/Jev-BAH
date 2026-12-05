import pytest

from jev_bah.controller.calibration import CalibrationBinding, calibration_metrics
from jev_bah.controller.decision_gate import Action, DecisionGate
from jev_bah.controller.voc import UtilityEstimate, value_of_computation


def test_uncalibrated_gate_is_fail_closed():
    decision = DecisionGate(CalibrationBinding("NOT_MEASURED"), shadow_only=True).decide(
        Action.JEV_RERANK, conservative_delta_q=1.0, in_distribution=True, budget_approved=True)
    assert decision.action is Action.RAG_ONLY and decision.shadow_action is Action.JEV_RERANK
    assert "UNCALIBRATED" in decision.reason and "SHADOW_ONLY" in decision.reason


def test_calibrated_gate_requires_positive_conservative_value():
    binding = CalibrationBinding("CALIBRATED", "m", "f", "s", "p", "price")
    decision = DecisionGate(binding, shadow_only=False).decide(
        Action.JEV_VERIFY, conservative_delta_q=0.0, in_distribution=True, budget_approved=True)
    assert decision.action is Action.RAG_ONLY


def test_fully_bound_gate_can_activate():
    binding = CalibrationBinding("CALIBRATED", "m", "f", "s", "p", "price", "index", "corpus",
                                 "candidate", "artifact", "protocol", True)
    decision = DecisionGate(binding, shadow_only=False).decide(
        Action.JEV_VERIFY, conservative_delta_q=0.01, in_distribution=True, budget_approved=True)
    assert decision.active and decision.action is Action.JEV_VERIFY


def test_value_of_computation_penalizes_cost_and_latency():
    rag = UtilityEstimate(0.5, 0.0, 10.0, 0.5)
    jev = UtilityEstimate(0.6, 0.1, 20.0, 0.52)
    point, lower = value_of_computation(jev, rag, cost_weight=1.0, latency_weight=0.001)
    assert point < 0.1 and lower < point


def test_calibration_metrics_are_computable():
    metrics = calibration_metrics([0.1, 0.9], [0, 1], bins=2)
    assert metrics["brier_score"] == pytest.approx(0.01) and metrics["ece"] == pytest.approx(0.1)

