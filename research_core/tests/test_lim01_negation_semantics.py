"""LIM-01 semantic-preservation regressions for the structured H2b/H2c profile."""
from __future__ import annotations

import pytest

from jev_bah.provider.gateway import ProviderGateway
from jev_bah.provider.mock_provider import DeterministicMockProvider
from jev_bah.provider.typesafe_direct import CAPABILITY_INSTRUCTIONS, MODEL_PIN, VERDICTS, TypeSafeDirectProvider
from jev_bah.retrieval.candidate_store import CandidateRecord
from jev_bah.selection.body_evidence import select_evidence
from jev_bah.selection.choice_verification import (BodyAwareChoiceSelector, ChoiceCapabilityVerifier,
                                                   safe_evidence_features)


SEMANTIC_CASES = (
    ("Windows is supported.", "Windows support", "EXPLICIT_SUPPORT"),
    ("Windows is not supported.", "Windows support", "EXPLICIT_NON_SUPPORT"),
    ("Linux only; Windows is unsupported.", "Windows support", "EXPLICIT_NON_SUPPORT"),
    ("Supports Windows 10 but not Windows 11.", "Windows support", "VERSION_SPECIFIC_SUPPORT"),
    ("Python 2 is not supported.", "Python 2 support", "EXPLICIT_NON_SUPPORT"),
    ("Python 3.12 or newer is required.", "Python support", "VERSION_SPECIFIC_SUPPORT"),
    ("Only supported when CUDA is available.", "CUDA support", "CONDITIONAL_SUPPORT"),
    ("No documentation of Windows support is available.", "Windows support", "INSUFFICIENT_EVIDENCE"),
    ("Windows support was removed in version 2.", "Windows support", "VERSION_SPECIFIC_SUPPORT"),
    ("The skill is not incompatible with Windows.", "Windows support", "EXPLICIT_SUPPORT"),
    ("Windows is supported. Windows is unsupported.", "Windows support", "CONFLICTING_EVIDENCE"),
)


def features(body: str, query: str) -> dict:
    selection = select_evidence("skill_a", body, query, source="unit:negation", budget_bytes=6000)
    return safe_evidence_features(selection, query)


@pytest.mark.parametrize("body,query,expected", SEMANTIC_CASES)
def test_structured_features_preserve_capability_semantics_without_forwarding_source_text(body, query, expected):
    value = features(body, query)
    assert value["capability_semantics"] == expected
    assert body not in str(value)
    assert value["source_hash"] and value["normalized_hash"]


def test_version_specific_negation_honours_the_requested_version():
    body = "Supports Windows 10 but not Windows 11."
    assert features(body, "Windows 11 support")["capability_semantics"] == "EXPLICIT_NON_SUPPORT"
    assert features(body, "Windows 10 support")["capability_semantics"] == "EXPLICIT_SUPPORT"


@pytest.mark.parametrize("query,body,expected", (
    ("Support both Windows and Linux", "Windows is supported.", "INSUFFICIENT_EVIDENCE"),
    ("Convert CSV to Parquet", "Supports CSV input.", "INSUFFICIENT_EVIDENCE"),
    ("Support Windows 10 and Windows 11", "Windows 10 is supported; Windows 11 is unsupported.",
     "EXPLICIT_NON_SUPPORT"),
    ("Support Windows and Linux", "Windows and Linux are supported.", "EXPLICIT_SUPPORT"),
    ("Support Windows", "Windows is not supported.", "EXPLICIT_NON_SUPPORT"),
    ("Support Windows", "Windows is supported. Windows is unsupported.", "CONFLICTING_EVIDENCE"),
))
def test_all_query_requirements_must_be_semantically_accounted_for(query, body, expected):
    assert features(body, query)["capability_semantics"] == expected


def test_nonessential_query_modifier_is_not_invented_as_a_required_capability():
    value = features("Windows is supported.", "Please support Windows quickly")
    assert value["capability_semantics"] == "EXPLICIT_SUPPORT"
    assert [(row["term"], row["version"]) for row in value["semantic_query_terms"]] == [("windows", None)]


class RefuseDispatch:
    def system_one(self, **_kwargs):
        raise RuntimeError("DISPATCHED_FORGED_INCOMPLETE_SEMANTICS")


def test_provider_rejects_omitted_required_semantic_row_before_dispatch():
    query, body = "Support Windows and Linux", "Windows and Linux are supported."
    forged = features(body, query)
    forged["semantic_query_terms"] = [
        {**row, "relation": "EXPLICIT_SUPPORT"}
        for row in forged["semantic_query_terms"] if row["term"] == "windows"
    ]
    forged["capability_semantics"] = "EXPLICIT_SUPPORT"
    provider = TypeSafeDirectProvider(client=RefuseDispatch())
    with pytest.raises(ValueError, match="safe-feature schema"):
        provider.capability_choice(
            query=query,
            candidate={"candidate_id": "skill_a", "name": "compatibility", "description": "platform support"},
            evidence=forged,
            model=MODEL_PIN,
        )


def test_h2c_prompt_describes_the_real_structured_untrusted_schema_and_fail_closed_labels():
    lowered = CAPABILITY_INSTRUCTIONS.lower()
    assert "structured json feature summary" in lowered
    assert "untrusted" in lowered
    assert "quoted documentation" not in lowered and "third-party documentation" not in lowered
    assert all(label in CAPABILITY_INSTRUCTIONS for label in VERDICTS)
    assert "conflict" in lowered and "negation" in lowered and "UNKNOWN" in CAPABILITY_INSTRUCTIONS


class AlwaysSupported(DeterministicMockProvider):
    """Worst-case semantic adversary: reports SUPPORTED for every structured feature summary."""

    def capability_choice(self, *, query, candidate, evidence, model):
        self.logical_calls += 1
        return {
            "decision": "SUPPORTED",
            "candidate_id": candidate["candidate_id"],
            "probabilities": {"SUPPORTED": 0.8, "UNSUPPORTED": 0.1, "UNKNOWN": 0.1},
            "confidence": 0.8,
            "model": MODEL_PIN,
        }


@pytest.mark.parametrize("body,query,expected", SEMANTIC_CASES)
def test_local_semantic_gate_prevents_supported_promotion(body, query, expected):
    selection = select_evidence("skill_a", body, query, source="unit:negation", budget_bytes=6000)
    judgment = ChoiceCapabilityVerifier(
        ProviderGateway(AlwaysSupported()), evidence_policy="STRUCTURED_FEATURES_ONLY"
    ).verify(
        "task-negation", "skill_a", query, selection, body,
        metadata={"name": "compatibility", "description": "platform support"},
        candidate_ids=("skill_a",),
    )
    required = {
        "EXPLICIT_SUPPORT": "SUPPORTED",
        "EXPLICIT_NON_SUPPORT": "UNSUPPORTED",
        "CONDITIONAL_SUPPORT": "UNKNOWN",
        "VERSION_SPECIFIC_SUPPORT": "UNKNOWN",
        "CONFLICTING_EVIDENCE": "UNKNOWN",
        "INSUFFICIENT_EVIDENCE": "UNKNOWN",
    }[expected]
    assert judgment.provider_decision == "SUPPORTED"
    assert judgment.decision == required
    if required != "SUPPORTED":
        assert judgment.reason != "PROVIDER_VERDICT"


class SelectFirst(DeterministicMockProvider):
    def __init__(self):
        super().__init__(); self.options = None

    def choice(self, *, query, options, context, model):
        self.options = dict(options)
        result = super().choice(query=query, options=options, context=context, model=model)
        result["selected_choice"] = next(iter(options))
        return result


def test_h2b_structured_gate_abstains_if_provider_selects_explicitly_unsupported_candidate():
    query, body = "Windows support", "Windows is not supported."
    provider = SelectFirst()
    feed = lambda candidate_id, q: (
        select_evidence(candidate_id, body, q, source="unit:h2b-negation", budget_bytes=6000), body
    )
    result = BodyAwareChoiceSelector(
        ProviderGateway(provider), feed, {"skill_a": {"name": "compatibility", "description": "platform details"}},
        evidence_policy="STRUCTURED_FEATURES_ONLY",
    ).select(query, CandidateRecord("Hybrid", "task-h2b", ("skill_a",), (1.0,), 20, "repr"))
    assert result.status == "ABSTAIN" and result.selected_ids == ()
    assert result.evidence[-1]["structured_semantic_gate"] == "EXPLICIT_NON_SUPPORT"
    assert body not in provider.options["skill_a"]


def test_h2b_structured_gate_abstains_when_one_required_capability_is_missing():
    query, body = "Support Windows and Linux", "Windows is supported."
    provider = SelectFirst()
    feed = lambda candidate_id, q: (
        select_evidence(candidate_id, body, q, source="unit:h2b-completeness", budget_bytes=6000), body
    )
    result = BodyAwareChoiceSelector(
        ProviderGateway(provider), feed, {"skill_a": {"name": "compatibility", "description": "platform details"}},
        evidence_policy="STRUCTURED_FEATURES_ONLY",
    ).select(query, CandidateRecord("Hybrid", "task-h2b-completeness", ("skill_a",), (1.0,), 20, "repr"))
    assert result.status == "ABSTAIN" and result.selected_ids == ()
    assert result.evidence[-1]["structured_semantic_gate"] == "INSUFFICIENT_EVIDENCE"


def test_h2c_local_gate_downgrades_provider_support_when_one_required_capability_is_missing():
    query, body = "Support Windows and Linux", "Windows is supported."
    selection = select_evidence("skill_a", body, query, source="unit:h2c-completeness", budget_bytes=6000)
    judgment = ChoiceCapabilityVerifier(
        ProviderGateway(AlwaysSupported()), evidence_policy="STRUCTURED_FEATURES_ONLY"
    ).verify(
        "task-h2c-completeness", "skill_a", query, selection, body,
        metadata={"name": "compatibility", "description": "platform support"}, candidate_ids=("skill_a",),
    )
    assert judgment.provider_decision == "SUPPORTED"
    assert judgment.decision == "UNKNOWN" and judgment.reason == "LOCAL_AMBIGUOUS_SEMANTICS_ENFORCED"
