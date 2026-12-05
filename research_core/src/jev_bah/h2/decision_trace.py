"""Task-level decision traces for the repaired H2 arms.

A trace records every input the decision used (never Gold), every step with its reason code, and the identity and
declared purpose of every provider request.  ``request_identity`` reproduces ProviderGateway._request's request_id
exactly, so a trace can be joined to the ledger/journal row of each physical dispatch.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..common import digest

FORBIDDEN_TRACE_KEYS = ("gold", "label", "qrel", "correct", "evaluat")


def request_identity(operation: str, request: dict) -> str:
    """Same identity as provider/gateway.py ProviderGateway._request (digest of operation + request kwargs)."""
    return digest({"operation": operation, "request": request})


@dataclass
class DecisionTrace:
    arm: str
    protocol: str
    task_id: str
    candidate_hash: str
    steps: list = field(default_factory=list)
    requests: list = field(default_factory=list)
    final_action: str | None = None
    selected_ids: tuple = ()
    reason: str | None = None

    def step(self, name: str, **details) -> None:
        self.steps.append({"step": name, **details})

    def request(self, operation: str, request: dict, purpose: str) -> str:
        if not isinstance(purpose, str) or not purpose:
            raise ValueError("H2_TRACE_REQUEST_PURPOSE_REQUIRED")      # no undocumented provider call
        identity = request_identity(operation, request)
        self.requests.append({"operation": operation, "request_id": identity, "purpose": purpose})
        return identity

    def finish(self, action: str, selected_ids, reason: str) -> None:
        if self.final_action is not None:
            raise ValueError("H2_TRACE_ALREADY_FINISHED")
        self.final_action, self.selected_ids, self.reason = action, tuple(selected_ids), reason

    def to_dict(self) -> dict:
        if self.final_action is None:
            raise ValueError("H2_TRACE_NOT_FINISHED")                   # no hidden default branch
        payload = {"schema": "jev-bah-h2-decision-trace-1", "arm": self.arm, "protocol": self.protocol,
                   "task_id": self.task_id, "candidate_hash": self.candidate_hash, "steps": self.steps,
                   "requests": self.requests, "final_action": self.final_action,
                   "selected_ids": list(self.selected_ids), "reason": self.reason}
        _assert_no_gold(payload)
        return payload


def _assert_no_gold(value, path="trace") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).casefold()
            if any(word in lowered for word in FORBIDDEN_TRACE_KEYS):
                raise ValueError("H2_TRACE_GOLD_DERIVED_FIELD:" + path + "." + str(key))
            _assert_no_gold(child, path + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_no_gold(child, f"{path}[{index}]")
