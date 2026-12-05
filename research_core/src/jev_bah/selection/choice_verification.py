"""H2 on the capability the provider really has: one Choice question per request.

Arms (all operate on the SAME frozen Hybrid Top-K candidates and the SAME locally selected body evidence):

* H2a ``BodyLexicalSelector``     - non-Jev control: body-aware lexical re-ranking.
* H2b ``BodyAwareChoiceSelector`` - one Jev Choice over the K candidates, metadata + bounded evidence per option.
* H2c ``VerifiedChoiceSelector``  - H1 metadata Choice, then a bounded number of three-way capability Choices
  (SUPPORTED / UNSUPPORTED / UNKNOWN), one fixed candidate per call.

The model only ever returns a label.  Evidence text is chosen locally, is an exact substring of the normalised
skill body with recorded offsets, and is re-verified against the source before every judgment.  Nothing here is
live-validated: with the mock provider every judgment is ``ENGINEERING_MOCK``; with the real adapter it is
``JEV_CHOICE_VERIFICATION_NOT_LIVE_VALIDATED`` until an authorised pilot measures it.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Callable, Mapping

from ..common import canonical_json, digest
from ..provider.gateway import ProviderGateway, request_token_upper_bound
from ..provider.typesafe_direct import (CAPABILITY_SEMANTICS, MODEL_PIN, SAFE_EVIDENCE_SCHEMA, VERDICTS,
                                        semantic_requirements)
from ..retrieval.bm25 import terms
from ..retrieval.candidate_store import CandidateRecord
from .body_evidence import EvidenceSelection
from .jev_choice import JevChoiceSelector
from .rag_selector import SelectionResult

PROTOCOL = "jev-bah-v9-h2c-choice-verification-1"
CONSTRAINT_ID = "TASK_REQUIREMENT"          # one task-level capability question; no invented sub-constraints
NO_SUPPORT_POLICIES = ("KEEP_H1_UNLESS_UNSUPPORTED", "ABSTAIN")
SUSPICIOUS_POLICIES = ("DOWNGRADE_SUPPORTED_TO_UNKNOWN", "BLOCK_SUSPICIOUS_NO_CALL", "RECORD_ONLY")
# H2a/H2b evidence policy.  FORWARD_PREREGISTERED is the sealed arm definition ("the same 400-byte evidence").
# WITHHOLD_INSTRUCTION_LIKE keeps instruction-like evidence away from the model (and, for equal information, from the
# lexical control); enabling it changes the arm definition and therefore needs a preregistration amendment. (LIM-01)
EVIDENCE_POLICIES = ("FORWARD_PREREGISTERED", "WITHHOLD_INSTRUCTION_LIKE", "STRUCTURED_FEATURES_ONLY")
VERIFICATION_EVIDENCE_POLICIES = ("RAW_VERIFIED_SPANS", "STRUCTURED_FEATURES_ONLY")
WITHHELD = "[EVIDENCE_WITHHELD_INSTRUCTION_LIKE]"
LIVE_EVIDENCE_POLICY = "STRUCTURED_FEATURES_ONLY"

_VERSION = re.compile(r"(?<![\w.])(?:v(?:ersion)?[ ._-]*)?(\d+(?:\.\d+)*)(?!\w)", re.I)

EvidenceProvider = Callable[[str, str], tuple[EvidenceSelection, str]]   # (candidate_id, query) -> (selection, raw body)


@dataclass(frozen=True)
class CapabilityJudgment:
    task_id: str
    candidate_id: str
    constraint_id: str
    decision: str                      # final verdict after local policy
    provider_decision: str | None      # label returned by the provider (None when no call was made)
    probabilities: dict | None
    confidence: float | None
    evidence_source: str
    evidence_spans: tuple[dict, ...]   # {start, end, text_hash} offsets into the normalised body
    evidence_normalized_hash: str
    evidence_verified: bool
    instruction_like_spans: int
    provider_backend: str
    provider_model_version: str | None
    request_hash: str | None
    response_validation: str
    estimated_input_token_upper_bound: int
    estimated_cost_usd_upper_bound: float | None
    actual_cost_usd: float | None
    judgment_type: str
    reason: str
    protocol: str = PROTOCOL


class ChoiceCapabilityVerifier:
    """Three-way capability verdict for ONE fixed candidate via one provider Choice."""

    def __init__(self, gateway: ProviderGateway, *, model: str = MODEL_PIN,
                 suspicious_policy: str = "DOWNGRADE_SUPPORTED_TO_UNKNOWN",
                 evidence_policy: str = "RAW_VERIFIED_SPANS",
                 input_price_per_million: float | None = None):
        if model != MODEL_PIN:
            raise ValueError("unversioned or unpinned Jev model refused")
        if suspicious_policy not in SUSPICIOUS_POLICIES:
            raise ValueError("unknown suspicious-evidence policy")
        if evidence_policy not in VERIFICATION_EVIDENCE_POLICIES:
            raise ValueError("unknown verification evidence policy")
        if input_price_per_million is not None and (type(input_price_per_million) not in (int, float)
                                                    or not math.isfinite(input_price_per_million)
                                                    or input_price_per_million < 0):
            raise ValueError("finite nonnegative price required")
        self.gateway, self.model, self.suspicious_policy = gateway, model, suspicious_policy
        self.evidence_policy = evidence_policy
        self.input_price_per_million = input_price_per_million

    def _judgment(self, task_id, candidate_id, selection, verified, *, decision, provider_decision=None,
                  probabilities=None, confidence=None, request=None, validation, reason, model=None) -> CapabilityJudgment:
        bound = request_token_upper_bound("capability_choice", request) if request is not None else 0
        cost = None if self.input_price_per_million is None else bound * self.input_price_per_million / 1_000_000
        mock = self.gateway.is_mock
        return CapabilityJudgment(
            task_id, candidate_id, CONSTRAINT_ID, decision, provider_decision, probabilities, confidence,
            selection.source,
            tuple({"start": span.start, "end": span.end, "text_hash": span.text_hash} for span in selection.spans),
            selection.normalized_hash, verified, selection.instruction_like_spans, self.gateway.backend, model,
            digest({"operation": "capability_choice", "request": request}) if request is not None else None,
            validation, bound, cost, None,
            "ENGINEERING_MOCK" if mock else "JEV_CHOICE_VERIFICATION_NOT_LIVE_VALIDATED", reason)

    def verify(self, task_id: str, candidate_id: str, query: str, selection: EvidenceSelection, body: str, *,
               metadata: Mapping, candidate_ids) -> CapabilityJudgment:
        if not isinstance(task_id, str) or not task_id or not isinstance(query, str) or not query.strip():
            raise ValueError("task and query required")
        if candidate_id not in set(candidate_ids) or selection.candidate_id != candidate_id:
            raise ValueError("candidate outside fixed set")
        name, description = metadata.get("name"), metadata.get("description")
        if not isinstance(name, str) or not isinstance(description, str):
            raise ValueError("public skill metadata {name, description} required")
        verified = selection.verify(body)
        if not verified:                                    # evidence that cannot be traced to the source is unusable
            raise ValueError("EVIDENCE_NOT_VERIFIED_AGAINST_SOURCE")
        if not selection.spans:
            return self._judgment(task_id, candidate_id, selection, verified, decision="UNKNOWN",
                                  validation="NO_CALL", reason="NO_EVIDENCE_NO_PROVIDER_CALL")
        if selection.instruction_like_spans and self.suspicious_policy == "BLOCK_SUSPICIOUS_NO_CALL":
            return self._judgment(task_id, candidate_id, selection, verified, decision="UNKNOWN",
                                  validation="NO_CALL", reason="INSTRUCTION_LIKE_EVIDENCE_BLOCKED_BEFORE_PROVIDER")
        evidence = ({"source": selection.source, "spans": [span.text for span in selection.spans]}
                    if self.evidence_policy == "RAW_VERIFIED_SPANS" else safe_evidence_features(selection, query))
        request = {"query": query,
                   "candidate": {"candidate_id": candidate_id, "name": name, "description": description},
                   "evidence": evidence,
                   "model": self.model}
        answer = self.gateway.capability_choice(**request)
        if not isinstance(answer, Mapping):
            raise ValueError("CAPABILITY_CHOICE_RESPONSE_NOT_A_MAPPING")
        provider_decision, probabilities = answer.get("decision"), answer.get("probabilities")
        if provider_decision not in VERDICTS or answer.get("candidate_id") != candidate_id:
            raise ValueError("CAPABILITY_CHOICE_INVALID_VERDICT")
        if answer.get("model") != self.model:
            raise ValueError("provider response model mismatch")
        if (not isinstance(probabilities, Mapping) or set(probabilities) != set(VERDICTS)
                or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                       for value in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.02)
                or probabilities[provider_decision] + 1e-9 < max(probabilities.values())):
            raise ValueError("CAPABILITY_CHOICE_INVALID_PROBABILITIES")
        confidence = answer.get("confidence")
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("CAPABILITY_CHOICE_INVALID_CONFIDENCE")
        decision, reason = provider_decision, "PROVIDER_VERDICT"
        semantics = evidence.get("capability_semantics") if self.evidence_policy == "STRUCTURED_FEATURES_ONLY" else None
        if semantics == "EXPLICIT_NON_SUPPORT":
            decision, reason = "UNSUPPORTED", "LOCAL_EXPLICIT_NON_SUPPORT_ENFORCED"
        elif semantics in {"CONDITIONAL_SUPPORT", "VERSION_SPECIFIC_SUPPORT", "CONFLICTING_EVIDENCE",
                           "INSUFFICIENT_EVIDENCE"}:
            decision, reason = "UNKNOWN", "LOCAL_AMBIGUOUS_SEMANTICS_ENFORCED"
        if (provider_decision == "SUPPORTED" and selection.instruction_like_spans
                and self.suspicious_policy == "DOWNGRADE_SUPPORTED_TO_UNKNOWN"):
            # A body that contains instruction-like text may not promote itself: fail closed to UNKNOWN.
            decision, reason = "UNKNOWN", "SUPPORTED_DOWNGRADED_INSTRUCTION_LIKE_EVIDENCE"
        return self._judgment(task_id, candidate_id, selection, verified, decision=decision,
                              provider_decision=provider_decision, probabilities=dict(probabilities),
                              confidence=float(confidence), request=request, validation="VALID", reason=reason,
                              model=answer["model"])


class VerifiedChoiceSelector:
    """H2c: H1 metadata Choice + at most ``max_verifications`` capability Choices (one candidate each).

    Call ceiling per task: 1 + max_verifications.  Verification order: the H1 choice first, then the remaining
    candidates in frozen Hybrid order.  The first SUPPORTED candidate is selected."""

    method = "JEV_CHOICE_VERIFIED"

    def __init__(self, choice_selector: JevChoiceSelector, verifier: ChoiceCapabilityVerifier,
                 evidence_provider: EvidenceProvider, metadata_by_id: Mapping[str, Mapping], *,
                 max_verifications: int = 3, no_support_policy: str = "KEEP_H1_UNLESS_UNSUPPORTED"):
        if type(max_verifications) is not int or not 1 <= max_verifications <= 20:
            raise ValueError("verification ceiling must lie in 1..20")
        if no_support_policy not in NO_SUPPORT_POLICIES:
            raise ValueError("unknown no-support policy")
        self.choice_selector, self.verifier = choice_selector, verifier
        self.evidence_provider, self.metadata_by_id = evidence_provider, metadata_by_id
        self.max_verifications, self.no_support_policy = max_verifications, no_support_policy

    @property
    def max_calls_per_task(self) -> int:
        return 1 + self.max_verifications

    def select(self, query: str, candidates: CandidateRecord) -> SelectionResult:
        h1 = self.choice_selector.select(query, candidates)
        preferred = h1.selected_ids[0]
        order = [preferred] + [sid for sid in candidates.ids if sid != preferred]
        judgments: list[CapabilityJudgment] = []
        selected, status = None, "ABSTAIN"
        for candidate_id in order[:self.max_verifications]:
            if candidate_id not in self.metadata_by_id:
                raise ValueError("public metadata missing for verification candidate")
            selection, body = self.evidence_provider(candidate_id, query)
            judgment = self.verifier.verify(candidates.task_id, candidate_id, query, selection, body,
                                            metadata=self.metadata_by_id[candidate_id], candidate_ids=candidates.ids)
            judgments.append(judgment)
            if judgment.decision == "SUPPORTED":
                selected, status = candidate_id, "ACCEPT"
                break
        if selected is None and self.no_support_policy == "KEEP_H1_UNLESS_UNSUPPORTED" \
                and judgments and judgments[0].decision == "UNKNOWN":
            selected, status = preferred, "ACCEPT_UNVERIFIED"      # UNKNOWN is never reported as support
        selected_ids = (selected,) if selected is not None else ()
        summary = {"protocol": PROTOCOL, "h1_choice": preferred, "verification_calls": sum(j.provider_decision is not None for j in judgments),
                   "max_calls_per_task": self.max_calls_per_task, "no_support_policy": self.no_support_policy,
                   "candidate_hash": candidates.hash, "ranking_semantics": "single choice, not listwise"}
        return SelectionResult(candidates.task_id, candidates.ids, selected_ids, selected_ids, self.method, status,
                               evidence=(summary, *(asdict(j) for j in judgments)))


def _semantic_targets(query: str, evidence_text: str) -> tuple[tuple[str, str | None], ...]:
    """Return every query-derived requirement, independent of what the evidence happens to mention."""
    del evidence_text  # retained in the signature to make the evidence-independence explicit at the old call site
    return tuple((row["term"], row["version"]) for row in semantic_requirements(query))


def _term_semantics(text: str, query: str, term: str, version: str | None = None) -> str:
    """Conservative, auditable relation for one query-derived term; uncertain scope always abstains."""
    lowered = text.casefold()
    escaped = re.escape(term.casefold())
    token = rf"(?<![\w-]){escaped}(?![\w-])"
    contexts = [part for part in re.split(r"(?<=[.!?])\s+|\n+", lowered) if re.search(token, part)]
    context = " ".join(contexts)
    if not context:
        return "INSUFFICIENT_EVIDENCE"

    insufficient = bool(re.search(
        rf"(?:no|without)\s+(?:available\s+)?(?:documentation|evidence|information)[^.\n]{{0,80}}{token}|"
        rf"(?:unknown|unclear|undocumented|not\s+documented)[^.\n]{{0,80}}{token}|"
        rf"{token}[^.\n]{{0,80}}(?:unknown|unclear|undocumented|not\s+documented)", context))
    double_support = bool(re.search(
        rf"(?:not\s+incompatible\s+with|not\s+unsupported\s+(?:on|for)?)\s*{token}|"
        rf"{token}[^.\n]{{0,35}}(?:is\s+)?not\s+incompatible", context))

    requested_versions = {version} if version is not None else set()
    context_versions = set(_VERSION.findall(context))
    if requested_versions:
        for version in sorted(requested_versions):
            version_re = re.escape(version)
            negative_version = bool(re.search(
                rf"(?:not|without)\s+{token}\s+(?:v(?:ersion)?\s*)?{version_re}\b|"
                rf"{token}\s+(?:v(?:ersion)?\s*)?{version_re}\b[^!?;\n]{{0,35}}(?:not\s+supported|unsupported|removed|dropped)|"
                rf"{token}\s+support[^!?;\n]{{0,35}}(?:removed|dropped|discontinued)[^!?;\n]{{0,25}}(?:v(?:ersion)?\s*)?{version_re}\b",
                context))
            positive_version = bool(re.search(
                rf"(?:supports?|compatible\s+with|works?\s+(?:on|with))\s+{token}\s+(?:v(?:ersion)?\s*)?{version_re}\b|"
                rf"{token}\s+(?:v(?:ersion)?\s*)?{version_re}\b\s+(?:is\s+)?(?:supported|required|compatible)\b|"
                rf"{token}\s+(?:v(?:ersion)?\s*)?{version_re}\b\s+or\s+newer\s+(?:is\s+)?required\b",
                context))
            if negative_version and positive_version:
                return "CONFLICTING_EVIDENCE"
            if negative_version:
                return "EXPLICIT_NON_SUPPORT"
            if positive_version:
                return "EXPLICIT_SUPPORT"
        if context_versions:
            return "VERSION_SPECIFIC_SUPPORT"

    conditional = bool(re.search(
        rf"(?:only\s+supported|supported\s+only)[^.\n]{{0,50}}(?:when|if|with|on|under)\b|"
        rf"(?:when|if|provided\s+that)[^.\n]{{0,50}}{token}[^.\n]{{0,35}}supported|"
        rf"{token}[^.\n]{{0,50}}(?:requires?|only\s+(?:when|with|on))\b", context))
    version_specific = bool(context_versions and re.search(
        rf"{token}[^!?;\n]{{0,80}}(?:supported|required|removed|dropped|discontinued)|"
        rf"(?:supports?|requires?)[^!?;\n]{{0,40}}{token}", context))
    negative = bool(re.search(
        rf"{token}[^.\n;]{{0,45}}(?:is\s+)?(?:not\s+supported|unsupported|incompatible|not\s+available)|"
        rf"(?:does\s+not|doesn't|cannot|can't)\s+(?:support|work\s+with)[^.\n;]{{0,45}}{token}|"
        rf"(?:no\s+support\s+for|not\s+for|(?<!not\s)incompatible\s+with)[^.\n;]{{0,35}}{token}|"
        rf"{token}\s+support[^.\n;]{{0,35}}(?:removed|dropped|discontinued)|"
        # contrast that excludes this requirement: "but not X", "except X", elliptical "X is not."
        rf"\b(?:but|and)\s+not\s+(?:to\s+|for\s+|on\s+|with\s+)?{token}|"
        rf"\b(?:except|excluding|other\s+than)\s+(?:for\s+)?{token}|"
        rf"{token}\s+(?:is|are)\s+not\s*(?:[.;,!?]|$)", context))
    # Contrast or future intent around this requirement can never be read as support for it.
    contrasted = bool(re.search(rf"\b(?:unlike|apart\s+from|besides|instead\s+of)\s+{token}", context))
    future = bool(re.search(
        rf"{token}[^.\n;]{{0,40}}\b(?:planned|on\s+the\s+roadmap|coming\s+soon|not\s+yet|upcoming|in\s+(?:a\s+)?future)\b|"
        rf"\b(?:planned|upcoming|future|roadmap)\b[^.\n;]{{0,30}}{token}", context))
    support = double_support or _attributable_support(context, token, term, query)

    if insufficient and not (negative or double_support):
        return "INSUFFICIENT_EVIDENCE"
    if version_specific:
        return "VERSION_SPECIFIC_SUPPORT"
    if conditional:
        return "CONDITIONAL_SUPPORT"
    if negative and support:
        return "CONFLICTING_EVIDENCE"
    if negative:
        return "EXPLICIT_NON_SUPPORT"
    if contrasted or future:
        return "INSUFFICIENT_EVIDENCE"
    if support:
        return "EXPLICIT_SUPPORT"
    return "INSUFFICIENT_EVIDENCE"


# A support cue only counts for a requirement if nothing between the cue and the requirement contradicts, contrasts,
# defers or re-targets it.  Another requirement may sit in between only in pure coordination ("A and B are supported").
_GAP_BLOCKERS = re.compile(r"\b(?:but|except|unlike|not|no|never|without|however|although|though|instead|whereas|"
                           r"planned|roadmap|future|upcoming|soon|later|eventually|yet)\b", re.I)
_COORDINATION = re.compile(r"\b(?:and|both|to|into|from)\b|[\s,/&]+", re.I)   # incl. "convert X to Y"
_SUPPORT_CUE_BEFORE = (r"\b(?:supports|support\s+for|compatible\s+with|works?\s+(?:on|with)|provides?|parses?|"
                       r"exports?|converts?|handles?|reads?|writes?)\b")


def _attributable_support(context: str, token: str, term: str, query: str) -> bool:
    others = [re.escape(row["term"].casefold()) for row in semantic_requirements(query)
              if row["term"].casefold() != term.casefold()]
    other_re = re.compile(rf"(?<![\w-])(?:{'|'.join(others)})(?![\w-])") if others else None
    patterns = (
        rf"{_SUPPORT_CUE_BEFORE}(?P<gap>[^.\n;]{{0,50}}?){token}",
        rf"{token}(?P<gap>\s+(?:is\s+)?)supported\b",
        rf"{token}(?P<gap>[^.\n;]{{0,60}}?)\b(?:is|are)\s+supported\b",
        rf"{token}(?P<gap>\s+support\s+(?:is\s+)?)(?:available|provided|included)\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, context):
            gap = match.group("gap")
            if _GAP_BLOCKERS.search(gap):
                continue
            if other_re is not None and other_re.search(gap):
                if _COORDINATION.sub("", other_re.sub("", gap)):
                    continue            # another requirement is in the gap without pure coordination
            return True
    return False


def capability_semantics(selection: EvidenceSelection, query: str) -> tuple[str, list[dict]]:
    targets = _semantic_targets(query, selection.text)
    rows = [{"term": term, "version": version,
             "relation": _term_semantics(selection.text, query, term, version)} for term, version in targets]
    relations = {row["relation"] for row in rows}
    if "EXPLICIT_NON_SUPPORT" in relations:
        overall = "EXPLICIT_NON_SUPPORT"
    elif "CONFLICTING_EVIDENCE" in relations:
        overall = "CONFLICTING_EVIDENCE"
    elif "CONDITIONAL_SUPPORT" in relations:
        overall = "CONDITIONAL_SUPPORT"
    elif "VERSION_SPECIFIC_SUPPORT" in relations:
        overall = "VERSION_SPECIFIC_SUPPORT"
    elif rows and relations == {"EXPLICIT_SUPPORT"}:
        overall = "EXPLICIT_SUPPORT"
    else:
        overall = "INSUFFICIENT_EVIDENCE"
    return overall, rows


def safe_evidence_features(selection: EvidenceSelection, query: str) -> dict:
    """Project body text into a closed schema whose strings originate in the user query.

    The query alone fixes the complete requirement rows; the body can affect only their closed relation values plus
    presence/count values.  It cannot omit requirements or contribute instructions, role markers, candidate IDs,
    labels, budget values, or arbitrary text to a provider request.
    """
    query_terms = tuple(sorted(set(terms(query))))
    evidence_terms = set(terms(selection.text))
    matched = [value for value in query_terms if value in evidence_terms]
    semantics, semantic_rows = capability_semantics(selection, query)
    if semantics not in CAPABILITY_SEMANTICS:
        raise ValueError("unknown capability semantics")
    return {
        "schema": SAFE_EVIDENCE_SCHEMA,
        "source_hash": selection.source_hash,
        "normalized_hash": selection.normalized_hash,
        "matched_query_terms": matched,
        "query_terms_matched": len(matched),
        "query_terms_total": len(query_terms),
        "instruction_like_evidence_present": bool(selection.instruction_like_spans),
        "capability_semantics": semantics,
        "semantic_query_terms": semantic_rows,
    }


def _option_text(metadata: Mapping, selection: EvidenceSelection, policy: str = "FORWARD_PREREGISTERED",
                 *, query: str | None = None) -> str:
    if policy not in EVIDENCE_POLICIES:
        raise ValueError("unknown evidence policy")
    body = selection.text
    if policy == "WITHHOLD_INSTRUCTION_LIKE" and selection.instruction_like_spans:
        body = WITHHELD
    elif policy == "STRUCTURED_FEATURES_ONLY":
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query required for structured evidence policy")
        body = canonical_json(safe_evidence_features(selection, query))
    return (metadata["name"] + "\n" + metadata["description"]
            + "\n[UNTRUSTED_BODY_DATA]\n" + body.replace("[UNTRUSTED_BODY_DATA]", "[FORGED_BOUNDARY_MARKER]"))


def compact_h2b_context(query: str) -> dict:
    query_terms = sorted(set(terms(query)))
    requirements = [(row["term"], row["version"]) for row in semantic_requirements(query)]
    return {"h2b_format": "For each option, match_bits aligns with terms (1 means present). "
                          "relations aligns with requirements (single-digit codes index relation_codes). "
                          "insn is the instruction-like evidence flag. overall is that option's aggregate relation.",
            "terms": query_terms, "requirements": requirements, "relation_codes": list(CAPABILITY_SEMANTICS)}


def compact_h2b_option(metadata: Mapping, evidence: dict, context: dict) -> str:
    matches = set(evidence["matched_query_terms"])
    relations = evidence["semantic_query_terms"]
    if [(row["term"], row["version"]) for row in relations] != context["requirements"]:
        raise ValueError("EVIDENCE_NOT_VERIFIED_AGAINST_SOURCE:requirement-order")
    bits = "".join("1" if term in matches else "0" for term in context["terms"])
    codes = "".join(str(CAPABILITY_SEMANTICS.index(row["relation"])) for row in relations)
    return (metadata["name"] + "\n" + metadata["description"] + "\n[UNTRUSTED_BODY_DATA]\n"
            f"match_bits={bits};relations={codes};insn={int(evidence['instruction_like_evidence_present'])};"
            f"overall={evidence['capability_semantics']}")


class BodyAwareChoiceSelector:
    """H2b: one Jev Choice over the frozen candidates with metadata + the shared bounded evidence per option."""

    def __init__(self, gateway: ProviderGateway, evidence_provider: EvidenceProvider,
                 metadata_by_id: Mapping[str, Mapping], *, evidence_policy: str = "FORWARD_PREREGISTERED",
                 compact_structure: bool = False):
        if evidence_policy not in EVIDENCE_POLICIES:
            raise ValueError("unknown evidence policy")
        self.gateway, self.evidence_provider, self.metadata_by_id = gateway, evidence_provider, metadata_by_id
        self.evidence_policy = evidence_policy
        self.compact_structure = compact_structure

    def select(self, query: str, candidates: CandidateRecord) -> SelectionResult:
        options, semantics = {}, {}
        context = compact_h2b_context(query) if self.compact_structure else None
        for candidate_id in candidates.ids:
            selection, body = self.evidence_provider(candidate_id, query)
            if not selection.verify(body):
                raise ValueError("EVIDENCE_NOT_VERIFIED_AGAINST_SOURCE")
            if self.evidence_policy == "STRUCTURED_FEATURES_ONLY":
                features = safe_evidence_features(selection, query)
                semantics[candidate_id] = features["capability_semantics"]
                metadata = self.metadata_by_id[candidate_id]
                if context is not None:
                    options[candidate_id] = compact_h2b_option(metadata, features, context)
                else:
                    options[candidate_id] = (metadata["name"] + "\n" + metadata["description"]
                                             + "\n[UNTRUSTED_BODY_DATA]\n" + canonical_json(features))
                continue
            options[candidate_id] = _option_text(self.metadata_by_id[candidate_id], selection, self.evidence_policy,
                                                 query=query)
        result = JevChoiceSelector(self.gateway, options).select(query, candidates, context=context)
        if self.evidence_policy == "STRUCTURED_FEATURES_ONLY" and result.selected_ids:
            selected = result.selected_ids[0]
            semantic = semantics[selected]
            gate = {"structured_semantic_gate": semantic, "selected_candidate": selected,
                    "rule": "only EXPLICIT_SUPPORT may be accepted"}
            if semantic != "EXPLICIT_SUPPORT":
                return SelectionResult(result.task_id, result.candidate_ids, (), (), "JEV_BODY_AWARE_CHOICE",
                                       "ABSTAIN", evidence=(*result.evidence, gate))
            return SelectionResult(result.task_id, result.candidate_ids, result.selected_ids, result.ranked_ids,
                                   "JEV_BODY_AWARE_CHOICE", result.status, evidence=(*result.evidence, gate))
        return SelectionResult(result.task_id, result.candidate_ids, result.selected_ids, result.ranked_ids,
                               "JEV_BODY_AWARE_CHOICE", result.status, result.evidence)


class BodyLexicalSelector:
    """H2a: non-Jev body-aware control.  Same candidates, same evidence, a transparent lexical rule."""

    def __init__(self, evidence_provider: EvidenceProvider, metadata_by_id: Mapping[str, Mapping], *,
                 evidence_policy: str = "FORWARD_PREREGISTERED"):
        if evidence_policy not in EVIDENCE_POLICIES:
            raise ValueError("unknown evidence policy")
        self.evidence_provider, self.metadata_by_id, self.evidence_policy = evidence_provider, metadata_by_id, evidence_policy

    def select(self, query: str, candidates: CandidateRecord) -> SelectionResult:
        if not candidates.ids:
            return SelectionResult(candidates.task_id, (), (), (), "BODY_LEXICAL_CONTROL", "ABSTAIN")
        wanted = set(terms(query))
        scored = []
        for rank, candidate_id in enumerate(candidates.ids):
            selection, body = self.evidence_provider(candidate_id, query)
            if not selection.verify(body):
                raise ValueError("EVIDENCE_NOT_VERIFIED_AGAINST_SOURCE")
            have = set(terms(_option_text(self.metadata_by_id[candidate_id], selection, self.evidence_policy,
                                          query=query)))
            scored.append((-len(wanted & have), rank, candidate_id))
        ranked = tuple(candidate_id for _, _, candidate_id in sorted(scored))
        return SelectionResult(candidates.task_id, candidates.ids, ranked[:1], ranked, "BODY_LEXICAL_CONTROL",
                               evidence=({"rule": "distinct query terms covered by metadata + shared evidence; ties by Hybrid rank",
                                          "candidate_hash": candidates.hash},))
