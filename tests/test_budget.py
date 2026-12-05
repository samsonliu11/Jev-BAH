from decimal import Decimal

import pytest

from jevbah_public import budget as B


def test_reserve_matches_frozen_price_table():
    from jev_bah.controller.budget_guard import INPUT_PRICE, INPUT_CONTEXT_CEILING
    assert B.RESERVE_PER_REQUEST == INPUT_PRICE * INPUT_CONTEXT_CEILING / 1_000_000 == Decimal("0.001376256")
    assert B.worst_case_usd(1000) == Decimal("1.376256")


def test_effective_ceiling_takes_the_minimum():
    c, reasons = B.effective_ceiling(1000, B.BudgetLimits(max_requests=200, max_usd="0.1"))
    assert c == 72 and len(reasons) == 3
    assert B.effective_ceiling(1000, B.BudgetLimits())[0] == 1000


def test_live_check_requires_limits_and_blocks_incomplete_runs():
    plan = {"requests": B.plan_requests("FRESH_1000", 1000), "protocol_max_requests": 1000}
    assert any("USER_LIMITS_REQUIRED" in p for p in B.check(plan, B.BudgetLimits(), ledger_exposure_usd=Decimal(0)))
    probs = B.check(plan, B.BudgetLimits(max_requests=10, max_usd="5"), ledger_exposure_usd=Decimal(0))
    assert any("LIMITS_BELOW_PLANNED_RUN" in p for p in probs)
    assert B.check(plan, B.BudgetLimits(max_requests=1000, max_usd="1.376256"), ledger_exposure_usd=Decimal(0)) == []
    assert any("CAP" in p for p in B.check(plan, B.BudgetLimits(1000, "2"), ledger_exposure_usd=Decimal("39.5")))


def test_safety_settings_cannot_be_relaxed():
    plan = {"requests": B.plan_requests("FINAL_1000", 1000), "protocol_max_requests": 1000}
    assert "SAFETY_SETTINGS_CANNOT_BE_RELAXED" in B.check(plan, B.BudgetLimits(1000, "2", automatic_retry=True), ledger_exposure_usd=None)
    assert "SAFETY_SETTINGS_CANNOT_BE_RELAXED" in B.check(plan, B.BudgetLimits(1000, "2", stop_on_unknown_state=False), ledger_exposure_usd=None)


def test_phase_counts_unknown_before_routing_never_zero():
    r = B.plan_requests("FRESH_1000", 1000)
    assert r["phase_a"] == "UNKNOWN_UNTIL_ROUTED" and r["total"] == 1000


def test_budget_terms_say_internal_and_separate_from_provider_billing():
    assert B.BUDGET_TERMS == {"Budget type": "Internal reservation", "Provider billing": "Separate", "Automatic retries": "Disabled"}
    with pytest.raises(ValueError):
        B.minutes_to_seconds(-1)
