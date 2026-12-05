"""Multi-requirement completeness: support evidence must be attributable to EACH required capability.

Red tests added 2026-11-17 (Claude final audit): before the fix, a support cue belonging to one requirement was borrowed
by another requirement in the same sentence (participle "supported", contrast "but not", "unlike", future "planned"),
so an incomplete match passed the EXPLICIT_SUPPORT gate.  Only explicit, attributable, unconflicted support for every
query-derived requirement may yield EXPLICIT_SUPPORT; anything uncertain stays below it.
"""
from __future__ import annotations

import pytest

from jev_bah.selection.body_evidence import select_evidence
from jev_bah.selection.choice_verification import capability_semantics


def semantics(query: str, body: str) -> tuple[str, dict]:
    selection = select_evidence("a", "# tool\n\n" + body, query, source="unit:attribution", budget_bytes=6000)
    overall, rows = capability_semantics(selection, query)
    return overall, {row["term"] + (row["version"] or ""): row["relation"] for row in rows}


@pytest.mark.parametrize("query,body", [
    ("Support Windows and Linux", "Windows is supported, Linux is not."),
    ("Support Windows and Linux", "Windows is supported and Linux support is planned."),
    ("Support Windows and Linux", "Supports Windows but not Linux."),
    ("Support Windows and Linux", "Windows, unlike Linux, is supported."),
    ("Support Windows and Linux", "Supports Windows; Linux support is on the roadmap."),
    ("Support Windows and Linux", "Supports all platforms except Linux. Windows is supported."),
    ("Convert CSV to Parquet", "Converts CSV files, but not to Parquet."),
    ("Support both Windows and Linux", "Windows is supported."),
    ("Convert CSV to Parquet", "Supports CSV input."),
    ("Support Windows 10 and Windows 11", "Windows 10 supported; Windows 11 unsupported."),
    #another requirement in the gap with no contrast word: the cue belongs to windows, linux is only the mechanism
    ("Support Windows and Linux", "Supports Windows via the Linux compatibility layer."),
    ("Support Windows and Linux", "Linux tooling for Windows is supported."),
])
def test_incomplete_or_contrasted_support_is_never_explicit_support(query, body):
    overall, rows = semantics(query, body)
    assert overall != "EXPLICIT_SUPPORT", rows


@pytest.mark.parametrize("query,body,term,relation", [
    ("Support Windows and Linux", "Windows is supported, Linux is not.", "linux", "EXPLICIT_NON_SUPPORT"),
    ("Support Windows and Linux", "Supports Windows but not Linux.", "linux", "EXPLICIT_NON_SUPPORT"),
    ("Support Windows and Linux", "Supports all platforms except Linux. Windows is supported.", "linux",
     "EXPLICIT_NON_SUPPORT"),
])
def test_contrasted_requirement_is_recorded_as_non_support(query, body, term, relation):
    assert semantics(query, body)[1][term] == relation


@pytest.mark.parametrize("query,body", [
    ("Support Windows and Linux", "Windows and Linux are supported."),
    ("Support Windows and Linux", "Supports Windows and Linux."),
    ("Support Windows and Linux", "Windows is supported. Linux is supported."),
    ("Convert CSV to Parquet", "Converts CSV to Parquet."),
    ("Support Windows", "Windows is supported."),
    ("Support Windows", "Supports Windows, macOS and Linux."),
])
def test_genuine_complete_support_is_preserved(query, body):
    overall, rows = semantics(query, body)
    assert overall == "EXPLICIT_SUPPORT", rows


@pytest.mark.parametrize("query,body,expected", [
    ("Support Windows", "Windows is not supported.", "EXPLICIT_NON_SUPPORT"),
    ("Support Windows", "Windows is supported. Windows is not supported.", "CONFLICTING_EVIDENCE"),
    ("Support Windows", "Windows support is planned.", "INSUFFICIENT_EVIDENCE"),
])
def test_single_requirement_relations(query, body, expected):
    assert semantics(query, body)[0] == expected


def test_not_only_idiom_is_never_read_as_non_support():
    """Guard for the 'not X' non-support cue: "not only Windows but also Linux" affirms Windows."""
    assert semantics("Support Windows", "Not only Windows but also Linux is supported.")[0] != "EXPLICIT_NON_SUPPORT"


#end to end: the gates that consume the semantics --
from jev_bah.provider.gateway import ProviderGateway  # noqa: E402
from jev_bah.provider.mock_provider import DeterministicMockProvider  # noqa: E402
from jev_bah.retrieval.candidate_store import CandidateRecord  # noqa: E402
from jev_bah.selection.choice_verification import BodyAwareChoiceSelector, ChoiceCapabilityVerifier  # noqa: E402

PARTIAL = "# tool\n\nWindows is supported, Linux is not."
QUERY = "Support Windows and Linux"


class AlwaysSupported(DeterministicMockProvider):
    """Provider that claims SUPPORTED for anything and picks the first option: the gate must not trust it."""

    def capability_choice(self, **kw):
        out = super().capability_choice(**kw)
        out["decision"] = "SUPPORTED"; out["probabilities"] = {"SUPPORTED": 0.8, "UNSUPPORTED": 0.1, "UNKNOWN": 0.1}
        return out

    def choice(self, *, query, options, context, model):
        out = super().choice(query=query, options=options, context=context, model=model)
        out["selected_choice"] = sorted(options)[0]
        return out


def test_h2c_never_accepts_a_partially_supported_candidate():
    selection = select_evidence("a", PARTIAL, QUERY, source="unit:a", budget_bytes=6000)
    judgment = ChoiceCapabilityVerifier(ProviderGateway(AlwaysSupported()), evidence_policy="STRUCTURED_FEATURES_ONLY").verify(
        "t", "a", QUERY, selection, PARTIAL, metadata={"name": "tool", "description": "cross-platform tool"},
        candidate_ids=["a"])
    assert judgment.provider_decision == "SUPPORTED" and judgment.decision != "SUPPORTED"


def test_h2b_abstains_instead_of_accepting_a_partially_supported_choice():
    bodies = {"a": PARTIAL, "b": "# other\n\nResizes images."}
    feed = lambda cid, q: (select_evidence(cid, bodies[cid], q, source="unit:" + cid, budget_bytes=400), bodies[cid])
    meta = {"a": {"name": "tool", "description": "cross-platform tool"}, "b": {"name": "img", "description": "images"}}
    record = CandidateRecord("Hybrid", "t", ("a", "b"), (1.0, 0.9), 20, "repr")
    out = BodyAwareChoiceSelector(ProviderGateway(AlwaysSupported()), feed, meta,
                                  evidence_policy="STRUCTURED_FEATURES_ONLY").select(QUERY, record)
    assert out.selected_ids == () and out.status == "ABSTAIN"
