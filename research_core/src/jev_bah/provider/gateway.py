"""Single guarded funnel for every provider request.

Non-mock dispatch requires, in this order: the paid flag, a priced ledger, a run-bound authorization, token
bounds that fit the per-question context, and a request whose conservative size bound fits the reservation.
The ledger (not the provider, not the caller) prices the reservation and the settlement.  A response journal
makes a settled call replayable after a crash without a second dispatch.
"""
from __future__ import annotations

import copy
import math
from decimal import Decimal
from dataclasses import dataclass, field

from ..common import canonical_json, digest
from ..controller.budget_guard import INPUT_CONTEXT_CEILING, OneTimeAuthorization, usd

CONTEXT_TOKENS_PER_QUESTION = 32768        # docs.typesafe.ai/models.md snapshot bound in V6 pricing manifest
REQUEST_FRAMING_TOKENS = 512               # allowance for wire framing/keys not present in the canonical payload
LIVE_OPERATIONS = ("choice", "capability_choice")   # both are ONE SDK Choice question; JSON `verify` is not offered


class PaidCallBlocked(RuntimeError):
    pass


class ProviderCapabilityBlocked(RuntimeError):
    pass


class ReconciliationRequired(RuntimeError):
    pass


def request_token_upper_bound(operation: str, request: dict) -> int:
    """Upper bound on input tokens: a token covers at least one UTF-8 byte of the content that is sent.

    For the Choice operations the measured content is the exact wire payload (state + question incl. the constant
    instructions and criteria); the framing allowance covers only server-side framing that is not sent."""
    from .typesafe_direct import wire_payload
    measured = {"operation": operation, "request": request}
    if operation in LIVE_OPERATIONS:
        try:
            measured = {"operation": operation, "wire": wire_payload(operation, request)}
        except (KeyError, TypeError, AttributeError, ValueError):
            pass            # malformed requests are refused by the provider before anything is sent
    return len(canonical_json(measured).encode("utf-8")) + REQUEST_FRAMING_TOKENS


@dataclass
class ProviderGateway:
    provider: object
    paid_api_allowed: bool = False
    ledger: object | None = None
    authorization: OneTimeAuthorization | None = None
    run_id: str = ""
    worst_case_usd: float | None = None
    input_upper: int | None = None
    output_upper: int | None = None
    fault_injector: object | None = None
    journal: object | None = None
    on_settlement: object | None = field(default=None, repr=False)
    on_reservation: object | None = field(default=None, repr=False)
    approved_historical_answers: dict = field(default_factory=dict, repr=False)
    carried_from_history: int = field(default=0, init=False)
    _cache: dict[str, dict] = field(default_factory=dict, init=False, repr=False)
    logical_calls: int = field(default=0, init=False)
    physical_dispatches: int = field(default=0, init=False)
    replayed_from_journal: int = field(default=0, init=False)

    @property
    def backend(self) -> str:
        return getattr(self.provider, "backend", "unknown")

    @property
    def is_mock(self) -> bool:
        from .mock_provider import DeterministicMockProvider
        return isinstance(self.provider, DeterministicMockProvider)

    def _guard(self) -> None:
        if self.is_mock:
            return
        if not self.paid_api_allowed:
            raise PaidCallBlocked("PAID_API_ALLOWED=false")
        if (self.ledger is None or self.authorization is None or not self.run_id
                or self.input_upper is None or self.output_upper is None):
            raise PaidCallBlocked("LEDGER_RESERVATION_AND_ONE_TIME_AUTHORIZATION_REQUIRED")
        if getattr(self.ledger, "input_only", False):
            if (self.input_upper, self.output_upper) != (INPUT_CONTEXT_CEILING, 0) or self.journal is None:
                raise PaidCallBlocked("INPUT_ONLY_REQUIRES_FULL_INPUT_RESERVE_AND_JOURNAL")
            return
        if any(type(value) is not int or value <= 0 for value in (self.input_upper, self.output_upper)):
            raise PaidCallBlocked("POSITIVE_INTEGER_TOKEN_BOUNDS_REQUIRED")
        if self.input_upper + self.output_upper > CONTEXT_TOKENS_PER_QUESTION:
            raise PaidCallBlocked("TOKEN_BOUNDS_EXCEED_PER_QUESTION_CONTEXT")

    def _priced_reservation(self) -> float | Decimal:
        cost = getattr(self.ledger, "cost", None)
        if not callable(cost):
            raise PaidCallBlocked("PRICED_LEDGER_REQUIRED")
        try:
            amount = cost(self.input_upper, self.output_upper)
        except Exception as error:
            raise PaidCallBlocked("PRICE_TABLE_REQUIRED") from error
        if isinstance(amount, Decimal):
            if not amount.is_finite() or amount <= 0:
                raise PaidCallBlocked("POSITIVE_FINITE_RESERVATION_REQUIRED")
            if self.worst_case_usd is not None and usd(self.worst_case_usd) != amount:
                raise PaidCallBlocked("WORST_CASE_USD_DIFFERS_FROM_BOUND_PRICE_TABLE")
            return amount
        if type(amount) not in (int, float) or not math.isfinite(amount) or amount <= 0:
            raise PaidCallBlocked("POSITIVE_FINITE_RESERVATION_REQUIRED")
        if self.worst_case_usd is not None and not math.isclose(self.worst_case_usd, amount, rel_tol=0, abs_tol=1e-12):
            raise PaidCallBlocked("WORST_CASE_USD_DIFFERS_FROM_BOUND_PRICE_TABLE")
        return float(amount)

    def _fault(self, stage: str) -> None:
        if self.fault_injector is not None:
            self.fault_injector(stage)

    def _request(self, operation: str, kwargs: dict) -> dict:
        self._guard()
        request_id = digest({"operation": operation, "request": kwargs})
        self.logical_calls += 1
        if request_id in self._cache:
            return copy.deepcopy(self._cache[request_id])
        if self.is_mock:
            result = getattr(self.provider, operation)(**kwargs)
            self._cache[request_id] = copy.deepcopy(result)
            return copy.deepcopy(result)
        if operation not in LIVE_OPERATIONS:
            raise ProviderCapabilityBlocked("BLOCKED_BY_PROVIDER_CAPABILITY: TypeSafe Direct exposes Choice, not JSON verify")
        assert self.ledger is not None and self.authorization is not None
        input_only = getattr(self.ledger, "input_only", False)
        if input_only and operation == "choice" and request_id in self.approved_historical_answers:
            answer = self.approved_historical_answers[request_id]
            if answer.get("model") != kwargs.get("model") or answer.get("selected_choice") not in kwargs["options"]:
                raise ReconciliationRequired("APPROVED_HISTORICAL_ANSWER_CONTRACT_MISMATCH")
            self.carried_from_history += 1
            self._cache[request_id] = copy.deepcopy(answer)
            return copy.deepcopy(answer)
        if self.journal is not None:
            replay = self.journal.get(request_id)
            if replay is not None:                      # paid once already; never dispatched again
                if input_only:
                    used = replay.pop("_usage", None)
                    if (not isinstance(used, dict) or any(type(used.get(k)) is not int for k in
                                                          ("input_tokens", "output_tokens"))
                            or not self.ledger.settled_request(request_id, self.run_id, self.authorization,
                                                               (used["input_tokens"], used["output_tokens"]))):
                        raise ReconciliationRequired("JOURNALED_RESPONSE_NOT_SETTLED")
                self.replayed_from_journal += 1
                self._cache[request_id] = copy.deepcopy(replay)
                return copy.deepcopy(replay)
        amount = self._priced_reservation()
        if request_token_upper_bound(operation, kwargs) > self.input_upper:
            raise PaidCallBlocked("REQUEST_EXCEEDS_RESERVED_INPUT_TOKEN_BOUND")
        self._fault("before_reserve")
        reserved = self.ledger.reserve(request_id, self.run_id, amount,
                                       self.input_upper, self.output_upper, self.authorization)
        if not reserved:
            raise PaidCallBlocked("COMPLETED_LEDGER_RECORD_HAS_NO_LOCAL_RESULT")
        marked_dispatched = False
        try:
            self._fault("after_reserve")
            if self.on_reservation is not None:
                self.on_reservation(amount)
            self.ledger.dispatched(request_id)
            marked_dispatched = True
            self.physical_dispatches += 1
            self._fault("after_dispatch")
            result = getattr(self.provider, operation)(**kwargs)
            self._fault("after_response")
            usage = result.pop("_usage", None)
            result.pop("_settled_cost_usd", None)        # provider-side cost is never trusted
            if (not isinstance(usage, dict) or type(usage.get("input_tokens")) is not int
                    or type(usage.get("output_tokens")) is not int
                    or min(usage["input_tokens"], usage["output_tokens"]) < 0):
                raise ValueError("provider response missing valid usage")
            if self.journal is not None:                 # write-ahead: the paid answer survives a later crash
                answer = {**result, "_usage": usage} if input_only else result
                self.journal.put(request_id, copy.deepcopy(answer))
            self._fault("before_settle")
            self.ledger.settle(request_id, self.ledger.cost(usage["input_tokens"], usage["output_tokens"]),
                               usage["input_tokens"], usage["output_tokens"])
        except BaseException as error:
            if marked_dispatched:
                try:
                    self.ledger.mark_unknown(request_id, type(error).__name__)
                except Exception as accounting_error:
                    # The committed dispatch marker retains the full reservation even if this write fails.
                    raise ReconciliationRequired(
                        f"LEDGER_UPDATE_FAILED:{type(error).__name__}:{type(accounting_error).__name__}"
                    ) from error
            if input_only and isinstance(error, Exception):
                raise ReconciliationRequired(f"REQUEST_UNSETTLED:{type(error).__name__}") from error
            raise
        self._fault("after_settle")
        if self.on_settlement is not None:
            self.on_settlement(request_id, result, usage)
        self._cache[request_id] = copy.deepcopy(result)
        return copy.deepcopy(result)

    def choice(self, **kwargs):
        return self._request("choice", kwargs)

    def capability_choice(self, **kwargs):
        return self._request("capability_choice", kwargs)

    def verify(self, **kwargs):
        return self._request("verify", kwargs)
