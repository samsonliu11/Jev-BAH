"""H2C_VERIFY_V2 - decision-relevant verification of the H1 choice.

R7 control flow (audit F5): H1 choice -> 3 paid capability Choices (H1 choice + next 2 Hybrid) -> a local regex
override discarded every provider verdict unless the local text already showed EXPLICIT_SUPPORT (never, 0/298) ->
ACCEPT never reached; 6 abstentions came from mis-scoped local negations; US$0.025118478 spent with no decision effect.

V2 (actions ACCEPT_CURRENT | REPLACE_WITH_VERIFIED | FALLBACK_TO_RAG | ABSTAIN_UNSAFE, each with a reason code):
  1. h1 = H1 metadata Choice (same request identity as arm H1 -> gateway cache, no new dispatch in the same session).
  2. Free local check of every HARD requirement (CAPABILITY_EVIDENCE_V1, scope-limited negation).
  3. No HARD requirement                         -> ACCEPT_CURRENT.
  4. h1 CONTRADICTS a HARD requirement            -> first Hybrid candidate with every HARD requirement SUPPORTED and
                                                    none contradicted (REPLACE_WITH_VERIFIED), else H0 if it
                                                    contradicts nothing (FALLBACK_TO_RAG), else ABSTAIN_UNSAFE.
  5. h1 has every HARD requirement SUPPORTED     -> ACCEPT_CURRENT.
  6. h1 has UNKNOWN requirements, none contradicted:
       LOCAL_ONLY (default)                       -> ACCEPT_CURRENT; no provider call (unvalidated verifier).
       PROVIDER_DECISION_RELEVANT (needs a VALIDATED verifier calibration) -> exactly one provider call on h1, made
                                                    only if a different safe alternative exists, because only an
                                                    UNSUPPORTED verdict could change the action; otherwise skipped.
Provider parse/schema errors raise CAPABILITY_CHOICE_* (counted as arm failure by the driver), never a silent default.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping

from ..provider.gateway import ProviderGateway
from ..provider.typesafe_direct import MODEL_PIN, VERDICTS
from ..retrieval.candidate_store import CandidateRecord
from ..selection.choice_verification import safe_evidence_features
from ..selection.jev_choice import JevChoiceSelector
from ..selection.rag_selector import SelectionResult
from .acceptance_policy import local_assessment
from .decision_trace import DecisionTrace
from .requirement_extractor import extract_requirements, hard_requirements

VERSION = "jev-bah-h2c-verification-2"
METHOD = "H2C_VERIFY_V2"
MODES = ("LOCAL_ONLY", "PROVIDER_DECISION_RELEVANT")
STATUS_OF_ACTION = {"ACCEPT_CURRENT": "ACCEPT", "REPLACE_WITH_VERIFIED": "ACCEPT_REPLACED",
                    "FALLBACK_TO_RAG": "ACCEPT_FALLBACK", "ABSTAIN_UNSAFE": "ABSTAIN"}


def verifier_validated(validation: Mapping | None, min_precision: float) -> bool:
    """A provider veto may act only with an independent validation of UNSUPPORTED precision (lower bound)."""
    if not isinstance(validation, Mapping) or validation.get("status") != "VALIDATED":
        return False
    bound = validation.get("unsupported_precision_lower")
    return type(bound) in (int, float) and math.isfinite(bound) and bound >= min_precision


def provider_verdict(gateway: ProviderGateway, request: dict, candidate_id: str) -> dict:
    answer = gateway.capability_choice(**request)
    if not isinstance(answer, Mapping):
        raise ValueError("CAPABILITY_CHOICE_RESPONSE_NOT_A_MAPPING")
    decision, probabilities, confidence = answer.get("decision"), answer.get("probabilities"), answer.get("confidence")
    if decision not in VERDICTS or answer.get("candidate_id") != candidate_id:
        raise ValueError("CAPABILITY_CHOICE_INVALID_VERDICT")
    if answer.get("model") != MODEL_PIN:
        raise ValueError("provider response model mismatch")
    if (not isinstance(probabilities, Mapping) or set(probabilities) != set(VERDICTS)
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in probabilities.values())
            or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.02)
            or probabilities[decision] + 1e-9 < max(probabilities.values())):
        raise ValueError("CAPABILITY_CHOICE_INVALID_PROBABILITIES")
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("CAPABILITY_CHOICE_INVALID_CONFIDENCE")
    return {"decision": decision, "confidence": float(confidence)}


class DecisionRelevantVerifiedSelector:
    method = METHOD

    def __init__(self, choice_selector: JevChoiceSelector, gateway: ProviderGateway, evidence_provider: Callable,
                 metadata_by_id: Mapping[str, Mapping], *, mode: str = "LOCAL_ONLY",
                 verifier_validation: Mapping | None = None, min_unsupported_precision: float = 0.9,
                 max_provider_calls: int = 1):
        if mode not in MODES:
            raise ValueError("unknown verification mode")
        if type(max_provider_calls) is not int or not 0 <= max_provider_calls <= 3:
            raise ValueError("provider call ceiling must lie in 0..3")
        self.choice_selector, self.gateway = choice_selector, gateway
        self.evidence_provider, self.metadata_by_id = evidence_provider, metadata_by_id
        self.mode, self.validation = mode, verifier_validation
        self.min_precision, self.max_provider_calls = min_unsupported_precision, max_provider_calls

    def _alternative(self, candidates, h1, assess) -> tuple[str | None, str | None]:
        for candidate_id in candidates.ids:
            row = assess(candidate_id)
            if candidate_id != h1 and row["evaluable"] and not row["contradicted"] and not row["unknown"]:
                return candidate_id, "REPLACE_WITH_VERIFIED"
        h0 = assess(candidates.ids[0])
        if candidates.ids[0] != h1 and h0["evaluable"] and not h0["contradicted"]:
            return candidates.ids[0], "FALLBACK_TO_RAG"
        return None, None

    def select(self, query: str, candidates: CandidateRecord) -> SelectionResult:
        trace = DecisionTrace(METHOD, VERSION, candidates.task_id, candidates.hash)
        requirements = extract_requirements(query)
        hard = hard_requirements(requirements)
        trace.step("requirements", extracted=[r.to_dict() for r in requirements], hard_count=len(hard))
        h1_result = self.choice_selector.select(query, candidates)
        h1 = h1_result.selected_ids[0]
        trace.request("choice", {"query": query, "options": {sid: self.choice_selector.skill_metadata[sid]
                                                              for sid in candidates.ids},
                                 "context": {}, "model": self.choice_selector.model},
                      "CURRENT_SELECTION: H1 metadata Choice (identical request to arm H1; cache hit in-session)")
        cache: dict[str, dict] = {}

        def assess(candidate_id):
            if candidate_id not in cache:
                body = self.evidence_provider(candidate_id, query)[1]
                cache[candidate_id] = local_assessment(requirements, candidate_id,
                                                       self.metadata_by_id[candidate_id], body)
            return cache[candidate_id]

        current = assess(h1)
        trace.step("local_check_current", assessment=current)
        validated = verifier_validated(self.validation, self.min_precision)
        if not hard:
            action, selected, reason = "ACCEPT_CURRENT", h1, "NO_HARD_REQUIREMENTS"
        elif current["contradicted"]:
            selected, action = self._alternative(candidates, h1, assess)
            action = action or "ABSTAIN_UNSAFE"
            reason = {"REPLACE_WITH_VERIFIED": "CURRENT_CONTRADICTS_HARD_REQUIREMENT_REPLACED_BY_LOCALLY_VERIFIED",
                      "FALLBACK_TO_RAG": "CURRENT_CONTRADICTS_HARD_REQUIREMENT_H0_SAFE",
                      "ABSTAIN_UNSAFE": "CURRENT_CONTRADICTS_AND_NO_SAFE_ALTERNATIVE"}[action]
        elif not current["unknown"]:
            action, selected, reason = "ACCEPT_CURRENT", h1, "ALL_HARD_SUPPORTED_LOCAL"
        elif self.mode == "LOCAL_ONLY" or not validated or self.max_provider_calls == 0:
            trace.step("provider_verification", called=False,
                       reason="DISABLED_LOCAL_ONLY" if self.mode == "LOCAL_ONLY" else "VERIFIER_NOT_VALIDATED")
            action, selected, reason = "ACCEPT_CURRENT", h1, "HARD_UNKNOWN_NOT_CONTRADICTED"
        else:
            alternative, alt_action = self._alternative(candidates, h1, assess)
            if alternative is None:
                trace.step("provider_verification", called=False, reason="SKIPPED_NO_DECISION_CHANGE_POSSIBLE")
                action, selected, reason = "ACCEPT_CURRENT", h1, "HARD_UNKNOWN_NO_SAFE_ALTERNATIVE"
            else:
                selection, _ = self.evidence_provider(h1, query)
                metadata = self.metadata_by_id[h1]
                request = {"query": query, "candidate": {"candidate_id": h1, "name": metadata["name"],
                                                         "description": metadata["description"]},
                           "evidence": safe_evidence_features(selection, query), "model": MODEL_PIN}
                trace.request("capability_choice", request,
                              f"VETO_CHECK: only UNSUPPORTED changes the action ({alt_action} -> {alternative})")
                verdict = provider_verdict(self.gateway, request, h1)
                trace.step("provider_verification", called=True, verdict=verdict)
                if verdict["decision"] == "UNSUPPORTED":
                    action, selected, reason = alt_action, alternative, "VALIDATED_PROVIDER_UNSUPPORTED"
                else:
                    action, selected, reason = "ACCEPT_CURRENT", h1, "PROVIDER_" + verdict["decision"] + "_NO_CHANGE"
        if selected is not None and selected not in candidates.ids:
            raise ValueError("H2C_SELECTION_OUTSIDE_CANDIDATES")
        trace.finish(action, (selected,) if selected else (), reason)
        selected_ids = (selected,) if selected else ()
        return SelectionResult(candidates.task_id, candidates.ids, selected_ids, selected_ids, METHOD,
                               STATUS_OF_ACTION[action], evidence=({"decision_trace": trace.to_dict()},))
