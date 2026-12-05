"""H2_SELECTIVE_VOC_V1 - default to Hybrid RAG; call Jev only when its calibrated value exceeds its cost.

Objective (all terms in CSU = "correct-selection units": expected number of correct selections per task):
    VOC(s, a) = ΔQ_lower(s, a) − λc · C(s, a) − λt · T(s, a)
      ΔQ_lower   conservative (Hoeffding) lower bound of P(correct | a, s) − P(correct | USE_RAG, s)     [CSU]
      C          expected settled cost of action a's physical requests                                     [USD]
      T          expected added wall time of action a                                                     [s]
      λc = 1 / V where V is the declared value of one correct selection                                   [CSU/USD]
      λt         declared value of one second                                                             [CSU/s]
    VOC(USE_RAG) = 0 by definition (C = T = 0 for the frozen local Hybrid top-1).
Rule: execute the feasible action with the largest VOC if it is strictly > 0, else USE_RAG.  A negative or zero
VOC never triggers an optional call.  VERIFY_CHOICE is feasible only when the calibration estimated it and the
verifier is validated.  ABSTAIN_UNSAFE is not a VOC action: it is the safety outcome when the executed choice
contradicts a HARD requirement and no non-contradicting fallback exists (calibrated mode only).

Fail-closed: without a CALIBRATED artifact (verified hash, allowed split) and declared λ, the controller is
NOT_CALIBRATED: no VOC is computed, the executed action is the protocol baseline USE_RAG (H0) only if the protocol
authorises it, and nothing adaptive runs.  The driver refuses this arm in paid live mode regardless.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

from ..retrieval.candidate_store import CandidateRecord
from ..selection.jev_choice import JevChoiceSelector
from ..selection.rag_selector import SelectionResult
from . import calibration as CAL
from .acceptance_policy import decide as acceptance_decide, local_assessment
from .decision_trace import DecisionTrace
from .requirement_extractor import extract_requirements, hard_requirements

VERSION = "jev-bah-h2-selective-voc-1"
METHOD = "H2_SVOC_V1"
ACTIONS = ("USE_RAG", "CALL_JEV", "VERIFY_CHOICE", "ABSTAIN_UNSAFE")
MAX_CALLS = {"USE_RAG": 0, "CALL_JEV": 1, "VERIFY_CHOICE": 2}


class ControllerBlocked(RuntimeError):
    pass


@dataclass(frozen=True)
class VOCParameters:
    value_per_correct_selection_usd: float | None      # V; λc = 1/V  [CSU per USD]
    latency_weight_csu_per_second: float | None         # λt           [CSU per s]
    verify_enabled: bool = False
    max_physical_calls_per_task: int = 2

    def complete(self) -> bool:
        v, lt = self.value_per_correct_selection_usd, self.latency_weight_csu_per_second
        return (type(v) in (int, float) and math.isfinite(v) and v > 0
                and type(lt) in (int, float) and math.isfinite(lt) and lt >= 0)


def voc(delta_q_lower: float, cost_usd: float, latency_s: float, params: VOCParameters) -> float:
    """Dimensionally consistent VOC in CSU per task."""
    values = (delta_q_lower, cost_usd, latency_s)
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError("VOC_INPUTS_MUST_BE_FINITE")
    if delta_q_lower > 1.0 + 1e-12:                 # a lower bound may fall below -1 at small n; never above 1
        raise ValueError("VOC_DELTA_Q_OUT_OF_RANGE")
    if cost_usd < 0 or latency_s < 0:
        raise ValueError("VOC_COST_AND_LATENCY_MUST_BE_NONNEGATIVE")
    if not params.complete():
        raise ValueError("VOC_PARAMETERS_NOT_DECLARED")
    lambda_c = 1.0 / params.value_per_correct_selection_usd            # CSU / USD
    return delta_q_lower - lambda_c * cost_usd - params.latency_weight_csu_per_second * latency_s


class SelectiveVOCController:
    def __init__(self, artifact: Mapping | None, params: VOCParameters, *, baseline_authorized: bool,
                 expected_artifact_sha256: str | None = None):
        self.params, self.baseline_authorized = params, baseline_authorized
        self.artifact, self.problem = None, None
        if artifact is None:
            self.problem = "NO_CALIBRATION_ARTIFACT"
        else:
            try:
                checked = CAL.verify_artifact(artifact, expected_artifact_sha256)
            except ValueError as error:
                self.problem = str(error)
            else:
                if checked["status"] != "CALIBRATED":
                    self.problem = "CALIBRATION_STATUS_" + str(checked["status"])
                elif not params.complete():
                    self.problem = "VOC_PARAMETERS_NOT_DECLARED"
                else:
                    self.artifact = checked

    @property
    def status(self) -> str:
        return "CALIBRATED" if self.artifact is not None else "NOT_CALIBRATED"

    def decide(self, features: Mapping) -> dict:
        if self.artifact is None:
            if not self.baseline_authorized:
                raise ControllerBlocked("H2_SVOC_NOT_CALIBRATED_AND_BASELINE_NOT_AUTHORISED:" + str(self.problem))
            return {"status": "NOT_CALIBRATED", "problem": self.problem, "proposed_action": "NOT_COMPUTABLE",
                    "executed_action": "USE_RAG", "voc_csu": {}, "reason": "FAIL_CLOSED_PROTOCOL_BASELINE"}
        row = CAL.lookup(self.artifact, features["hybrid_margin"])
        values = {"USE_RAG": 0.0}
        if MAX_CALLS["CALL_JEV"] <= self.params.max_physical_calls_per_task:
            values["CALL_JEV"] = voc(row["delta_lower_jev"], row["cost_usd_jev"], row["latency_s_jev"], self.params)
        if (self.params.verify_enabled and self.artifact.get("verify_estimated")
                and MAX_CALLS["VERIFY_CHOICE"] <= self.params.max_physical_calls_per_task):
            values["VERIFY_CHOICE"] = voc(row["delta_lower_verify"], row["cost_usd_verify"],
                                          row["latency_s_verify"], self.params)
        best = max(sorted(values), key=lambda a: (values[a], -ACTIONS.index(a)))
        executed = best if values[best] > 0 else "USE_RAG"
        return {"status": "CALIBRATED", "problem": None, "bin": row["bin"], "proposed_action": best,
                "executed_action": executed, "voc_csu": values,
                "reason": "POSITIVE_VOC" if executed != "USE_RAG" else "NO_POSITIVE_VOC"}


class SelectiveVOCSelector:
    method = METHOD

    def __init__(self, controller: SelectiveVOCController, choice_selector: JevChoiceSelector,
                 evidence_provider: Callable, metadata_by_id: Mapping[str, Mapping], *, verifier=None):
        self.controller, self.choice_selector = controller, choice_selector
        self.evidence_provider, self.metadata_by_id, self.verifier = evidence_provider, metadata_by_id, verifier

    def select(self, query: str, candidates: CandidateRecord) -> SelectionResult:
        trace = DecisionTrace(METHOD, VERSION, candidates.task_id, candidates.hash)
        features = CAL.decision_features(candidates)
        requirements = extract_requirements(query)
        hard = hard_requirements(requirements)
        decision = self.controller.decide(features)
        trace.step("controller", features=features, hard_count=len(hard), **decision)
        h0 = candidates.ids[0]
        body = lambda cid: self.evidence_provider(cid, query)[1]           # noqa: E731
        if decision["status"] == "NOT_CALIBRATED":
            shadow = local_assessment(requirements, h0, self.metadata_by_id[h0], body(h0))
            trace.step("shadow_local_check_h0", assessment=shadow, effect="NONE_SHADOW_ONLY")
            trace.finish("USE_RAG", (h0,), "NOT_CALIBRATED_PROTOCOL_BASELINE_H0")
            return SelectionResult(candidates.task_id, candidates.ids, (h0,), (h0,), METHOD, "ACCEPT_BASELINE",
                                   evidence=({"decision_trace": trace.to_dict()},))
        action = decision["executed_action"]
        if action == "VERIFY_CHOICE":
            if self.verifier is None:
                raise ControllerBlocked("H2_SVOC_VERIFY_ACTION_WITHOUT_VALIDATED_VERIFIER")
            result = self.verifier.select(query, candidates)
            inner = result.evidence[0]["decision_trace"]
            trace.step("verify_choice", inner_trace=inner)
            for request in inner["requests"]:
                trace.requests.append(request)
            trace.finish("VERIFY_CHOICE:" + inner["final_action"], result.selected_ids, inner["reason"])
            return SelectionResult(candidates.task_id, candidates.ids, result.selected_ids, result.selected_ids,
                                   METHOD, result.status, evidence=({"decision_trace": trace.to_dict()},))
        if action == "CALL_JEV":
            trace.request("choice", {"query": query, "options": {sid: self.choice_selector.skill_metadata[sid]
                                                                 for sid in candidates.ids},
                                     "context": {}, "model": self.choice_selector.model},
                          "CALL_JEV: positive calibrated VOC for the metadata Choice")
            proposed = self.choice_selector.select(query, candidates).selected_ids[0]
        else:
            proposed = h0
        assess = {cid: local_assessment(requirements, cid, self.metadata_by_id[cid], body(cid))
                  for cid in dict.fromkeys((proposed, h0))}
        trace.step("local_capability_check", assessments=list(assess.values()))
        verdict, selected, reason = acceptance_decide(len(hard), assess[proposed], assess[h0])
        final = {"ACCEPT_MODEL_CHOICE": action, "FALLBACK_TO_RAG": "USE_RAG",
                 "ABSTAIN_UNSAFE": "ABSTAIN_UNSAFE", "INSUFFICIENT_EVIDENCE": "ABSTAIN_UNSAFE"}[verdict]
        trace.finish(final, (selected,) if selected else (), reason)
        ids = (selected,) if selected else ()
        status = "ABSTAIN" if not ids else ("ACCEPT_JEV" if final == "CALL_JEV" else "ACCEPT_RAG")
        return SelectionResult(candidates.task_id, candidates.ids, ids, ids, METHOD, status,
                               evidence=({"decision_trace": trace.to_dict()},))
