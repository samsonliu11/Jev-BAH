from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from decimal import Decimal, ROUND_FLOOR

INPUT_PRICE_PER_MILLION = Decimal("0.042")          #jev-1.14.0 input price per million tokens
OUTPUT_PRICE_PER_MILLION = Decimal("0")
INPUT_UPPER_TOKENS = 32768                           #per-request reservation bound
RESERVE_PER_REQUEST = INPUT_PRICE_PER_MILLION * INPUT_UPPER_TOKENS / 1_000_000   #reserved usd per request
PROGRAMME_CAP_USD = Decimal("40")                    #programme ledger cap
BUDGET_TERMS = {"Budget type": "Internal reservation", "Provider billing": "Separate", "Automatic retries": "Disabled"}
BUDGET_TERMS_TEXT = " | ".join(f"{k}: {v}" for k, v in BUDGET_TERMS.items())
PRICE_NOTE = "Price: USD 0.042 per million input tokens, output free (typesafe-jev-1.14.0-input-only-r2, checked 2026-12-01)."


@dataclass
class BudgetLimits:
    max_requests: int | None = None
    max_usd: str | None = None           #decimal string
    max_minutes: float | None = None
    stop_on_unknown_state: bool = True   #fixed
    automatic_retry: bool = False        #fixed

    def as_dict(self) -> dict:
        return asdict(self)


def worst_case_usd(requests: int) -> Decimal:
    return RESERVE_PER_REQUEST * requests


def requests_affordable(max_usd: str | Decimal) -> int:
    return int((Decimal(str(max_usd)) / RESERVE_PER_REQUEST).to_integral_value(rounding=ROUND_FLOOR))


def plan_requests(round_id: str, task_count: int) -> dict:
    """Physical Jev requests planned for a round."""
    if round_id == "FRESH_1000":
        return {"total": task_count, "phase_a": "UNKNOWN_UNTIL_ROUTED", "phase_b": "UNKNOWN_UNTIL_ROUTED", "design": "online gate + completion"}
    return {"total": task_count, "phase_a": None, "phase_b": None, "design": "paired"}


def estimate(round_id: str, task_count: int, *, historical_mean_usd: Decimal | None = None) -> dict:
    req = plan_requests(round_id, task_count)
    out = {"requests": req, "worst_case_usd": str(worst_case_usd(req["total"])), "reserve_per_request_usd": str(RESERVE_PER_REQUEST),
           "price_note": PRICE_NOTE, "budget_terms": dict(BUDGET_TERMS)}
    if historical_mean_usd is not None:
        out["historical_mean_estimate_usd"] = str((historical_mean_usd * req["total"]).quantize(Decimal("0.000001")))
        out["historical_basis"] = "FRESH_1000 mean settled cost per request"
    return out


def effective_ceiling(protocol_max_requests: int, limits: BudgetLimits) -> tuple[int, list[str]]:
    """Dispatch ceiling from the protocol and the user limits."""
    reasons = [f"protocol: {protocol_max_requests}"]
    ceiling = protocol_max_requests
    if limits.max_requests is not None:
        if limits.max_requests < 0:
            raise ValueError("MAX_REQUESTS_NEGATIVE")
        ceiling = min(ceiling, limits.max_requests)
        reasons.append(f"user max requests: {limits.max_requests}")
    if limits.max_usd is not None:
        affordable = requests_affordable(limits.max_usd)
        ceiling = min(ceiling, affordable)
        reasons.append(f"user max USD {limits.max_usd} -> {affordable} requests at worst case")
    return ceiling, reasons


def check(plan: dict, limits: BudgetLimits, *, ledger_exposure_usd: Decimal | None) -> list[str]:
    """Problems that block a live run."""
    problems = []
    if not limits.stop_on_unknown_state or limits.automatic_retry:
        problems.append("SAFETY_SETTINGS_CANNOT_BE_RELAXED")
    total = plan["requests"]["total"]
    ceiling, _ = effective_ceiling(plan["protocol_max_requests"], limits)
    if limits.max_requests is None or limits.max_usd is None:
        problems.append("USER_LIMITS_REQUIRED: max requests and max USD")
    if ceiling < total:
        problems.append(f"LIMITS_BELOW_PLANNED_RUN: ceiling {ceiling} < planned {total}")
    if ledger_exposure_usd is not None and ledger_exposure_usd + worst_case_usd(total) > PROGRAMME_CAP_USD:
        problems.append("LOCAL_PROGRAMME_LEDGER_CAP_WOULD_BE_EXCEEDED")
    return problems


def confirmation_phrase(round_id: str, requests: int, max_usd: str) -> str:
    """Phrase the user types to authorise one paid run."""
    return f"RUN {round_id} {requests} REQUESTS MAX USD {max_usd}"


def minutes_to_seconds(minutes: float | None) -> float | None:
    if minutes is None:
        return None
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("MAX_MINUTES_INVALID")
    return minutes * 60.0


def _usd(value) -> str:
    return "unknown" if value is None else f"{value} USD"


def cost_rows(mode: str, *, settled=None, reserved=None, unknown=None, max_usd=None, historical=None, estimate=None,
              worst_case=None) -> list[tuple[str, str]]:
    """Labelled cost lines; actual, simulated and historical amounts never share a label or a total."""
    mode = (mode or "").upper()
    if mode == "FAKE":
        rows = [("Actual API Expenditure", "0 USD (Fake Provider: no paid requests)"), ("Simulated Expenditure", _usd(settled))]
        if estimate is not None:
            rows.append(("Simulated Estimated Expenditure", _usd(estimate)))
        if worst_case is not None:
            rows.append(("Simulated Worst-Case Expenditure", _usd(worst_case)))
        return rows
    if mode == "LIVE":
        parts = (settled, reserved, unknown)
        remaining = None
        if max_usd not in (None, "") and all(v is not None for v in parts):
            remaining = Decimal(str(max_usd)) - sum((Decimal(str(v)) for v in parts), Decimal(0))
        return [("Actual API Expenditure (settled)", _usd(settled)), ("Reserved, Not Yet Settled", _usd(reserved)),
                ("Unknown-State Exposure", _usd(unknown)),
                ("Remaining Internal Budget", _usd(remaining) if max_usd not in (None, "") else "no limit set")]
    if mode == "OFFLINE":
        return [("Historical Research Expenditure", _usd(historical)), ("Actual API Expenditure", "0 USD")]
    return [("Actual API Expenditure", "0 USD")]


def historical_costs() -> dict:
    """Settled cost of each frozen paper round (historical; never part of current spending)."""
    import json
    from . import DATA_DIR
    try:
        runs = json.loads((DATA_DIR / "frozen_records/RUN_SUMMARIES.json").read_text())
        return {rid: runs[rid]["settled_usd"] for rid in ("CALIBRATION_600", "FINAL_1000", "FRESH_1000") if rid in runs}
    except Exception:
        return {}
