"""H2B_ACCEPT_V2 - one body-aware Jev Choice + a contradiction-only acceptance policy with an explicit H0 fallback.

R7 rule (audit F3/F4):  accept(c*) <=> R(q) != {} AND every row of R(q) is EXPLICIT_SUPPORT  ->  0/2000 options passed.

V2 policy (pure function ``decide``; no hidden default branch - every path returns an explicit action + reason):
  H = HARD+REQUIRED requirements from REQUIREMENT_EXTRACTOR_V1; status(c, r) in {SUPPORTED, CONTRADICTED, UNKNOWN}.
  1. H empty                                      -> ACCEPT_MODEL_CHOICE   NO_HARD_REQUIREMENTS
  2. model choice has no skill text at all          -> FALLBACK_TO_RAG (H0 evaluable and not contradicted)
                                                     else INSUFFICIENT_EVIDENCE
  3. some r in H is CONTRADICTED for the choice     -> FALLBACK_TO_RAG if H0 != choice and H0 contradicts nothing in H
                                                     else ABSTAIN_UNSAFE
  4. otherwise                                      -> ACCEPT_MODEL_CHOICE   ALL_HARD_SUPPORTED | HARD_UNKNOWN_NOT_CONTRADICTED
UNKNOWN is not false; only explicit, in-scope contradiction of a mandatory requirement can reject a choice, and the
fallback is never a skill known to contradict a mandatory requirement.  FORBIDDEN (negated) requirements are recorded
in the trace but not enforced in V1 (a skill that *mentions* a forbidden tool is not evidence that it *uses* it).

Model interface: the Jev Choice request is byte-identical to R7 H2b (compact structured options + shared context),
so the provider-facing definition is unchanged and R7's recorded answers remain replayable.
"""
from __future__ import annotations

from typing import Callable, Mapping

from ..provider.gateway import ProviderGateway
from ..retrieval.candidate_store import CandidateRecord
from ..selection.choice_verification import compact_h2b_context, compact_h2b_option, safe_evidence_features
from ..selection.jev_choice import JevChoiceSelector
from ..selection.rag_selector import SelectionResult
from . import capability_evidence as CE
from .decision_trace import DecisionTrace
from .requirement_extractor import extract_requirements, hard_requirements

VERSION = "jev-bah-h2b-acceptance-2"
METHOD = "H2B_ACCEPT_V2"
ACTIONS = ("ACCEPT_MODEL_CHOICE", "FALLBACK_TO_RAG", "ABSTAIN_UNSAFE", "INSUFFICIENT_EVIDENCE")
STATUS_OF_ACTION = {"ACCEPT_MODEL_CHOICE": "ACCEPT", "FALLBACK_TO_RAG": "ACCEPT_FALLBACK",
                    "ABSTAIN_UNSAFE": "ABSTAIN", "INSUFFICIENT_EVIDENCE": "ABSTAIN"}
MODEL = "jev-1.14.0"


def local_assessment(requirements, candidate_id: str, metadata: Mapping, body: str) -> dict:
    """Free, deterministic per-candidate check of every HARD requirement (plus FORBIDDEN rows for the trace)."""
    relations = [CE.evaluate(r, candidate_id, metadata, body) for r in requirements
                 if r.requirement_type == "HARD" or r.polarity == "FORBIDDEN"]
    hard_ids = {r.requirement_id for r in hard_requirements(requirements)}
    hard = [rel for rel in relations if rel.requirement_id in hard_ids]
    return {"candidate_id": candidate_id, "evaluable": CE.skill_text_available(metadata, body),
            "contradicted": sorted(rel.canonical for rel in hard if rel.status == "CONTRADICTED"),
            "supported": sorted(rel.canonical for rel in hard if rel.status == "SUPPORTED"),
            "unknown": sorted(rel.canonical for rel in hard if rel.status == "UNKNOWN"),
            "relations": [rel.to_dict() for rel in relations]}


def decide(hard_count: int, choice: dict, h0: dict) -> tuple[str, str | None, str]:
    """(action, selected candidate or None, reason).  ``choice``/``h0`` are local_assessment() outputs."""
    if hard_count == 0:
        return "ACCEPT_MODEL_CHOICE", choice["candidate_id"], "NO_HARD_REQUIREMENTS"
    h0_safe = h0["evaluable"] and not h0["contradicted"]
    if not choice["evaluable"]:
        if h0_safe and h0["candidate_id"] != choice["candidate_id"]:
            return "FALLBACK_TO_RAG", h0["candidate_id"], "MODEL_CHOICE_HAS_NO_SKILL_TEXT"
        return "INSUFFICIENT_EVIDENCE", None, "NO_EVALUABLE_CHOICE_OR_FALLBACK"
    if choice["contradicted"]:
        if h0_safe and h0["candidate_id"] != choice["candidate_id"]:
            return "FALLBACK_TO_RAG", h0["candidate_id"], "MODEL_CHOICE_CONTRADICTS_HARD_REQUIREMENT"
        return "ABSTAIN_UNSAFE", None, "MODEL_CHOICE_CONTRADICTS_AND_NO_SAFE_FALLBACK"
    if choice["unknown"]:
        return "ACCEPT_MODEL_CHOICE", choice["candidate_id"], "HARD_UNKNOWN_NOT_CONTRADICTED"
    return "ACCEPT_MODEL_CHOICE", choice["candidate_id"], "ALL_HARD_SUPPORTED"


def h2b_model_request(query: str, candidates: CandidateRecord, evidence_provider, metadata_by_id) -> tuple[dict, dict]:
    """Options + context exactly as R7 BodyAwareChoiceSelector(STRUCTURED_FEATURES_ONLY, compact_structure=True)."""
    context = compact_h2b_context(query)
    options, bodies = {}, {}
    for candidate_id in candidates.ids:
        selection, body = evidence_provider(candidate_id, query)
        if not selection.verify(body):
            raise ValueError("EVIDENCE_NOT_VERIFIED_AGAINST_SOURCE")
        options[candidate_id] = compact_h2b_option(metadata_by_id[candidate_id],
                                                   safe_evidence_features(selection, query), context)
        bodies[candidate_id] = body
    return {"options": options, "context": context}, bodies


class RequirementAwareChoiceSelector:
    method = METHOD

    def __init__(self, gateway: ProviderGateway, evidence_provider: Callable, metadata_by_id: Mapping[str, Mapping]):
        self.gateway, self.evidence_provider, self.metadata_by_id = gateway, evidence_provider, metadata_by_id

    def select(self, query: str, candidates: CandidateRecord) -> SelectionResult:
        trace = DecisionTrace(METHOD, VERSION, candidates.task_id, candidates.hash)
        requirements = extract_requirements(query)
        hard = hard_requirements(requirements)
        trace.step("requirements", extracted=[r.to_dict() for r in requirements], hard_count=len(hard))
        model_inputs, bodies = h2b_model_request(query, candidates, self.evidence_provider, self.metadata_by_id)
        request = {"query": query, "options": model_inputs["options"], "context": model_inputs["context"],
                   "model": MODEL}
        trace.request("choice", request, "MODEL_CHOICE: proposes the arm's answer among the frozen Top-20")
        choice = JevChoiceSelector(self.gateway, model_inputs["options"]).select(
            query, candidates, context=model_inputs["context"]).selected_ids[0]
        h0 = candidates.ids[0]
        assess = {cid: local_assessment(requirements, cid, self.metadata_by_id[cid], bodies[cid])
                  for cid in dict.fromkeys((choice, h0))}
        trace.step("model_choice", candidate_id=choice, hybrid_rank=candidates.ids.index(choice) + 1)
        trace.step("local_capability_check", assessments=list(assess.values()))
        action, selected, reason = decide(len(hard), assess[choice], assess[h0])
        if selected is not None and selected not in candidates.ids:
            raise ValueError("H2B_SELECTION_OUTSIDE_CANDIDATES")
        trace.finish(action, (selected,) if selected else (), reason)
        selected_ids = (selected,) if selected else ()
        return SelectionResult(candidates.task_id, candidates.ids, selected_ids, selected_ids, METHOD,
                               STATUS_OF_ACTION[action], evidence=({"decision_trace": trace.to_dict()},))
