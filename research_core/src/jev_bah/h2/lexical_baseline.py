"""H2A_LEX_V2 - repaired non-Jev lexical control (bug repair of R7 H2a; NOT a Jev algorithm).

R7 defect (H2 root-cause audit, finding F1): the historical BodyLexicalSelector tokenised
canonical_json(safe_evidence_features(...)), whose ``semantic_query_terms[].term`` rows are copied from the QUERY, so
every candidate was credited with ~89 % of the query's own words.

Repair = a hard data-flow boundary:
* QueryFeatures are built from the query only.
* SkillFeatures are built from skill text only - name, description and the locally selected body evidence (exact,
  offset-verified substrings of the skill body).  No function here receives the query when skill features are built,
  and ``verify_provenance`` re-derives every skill term from its recorded sources.
* Score = |QueryFeatures ∩ SkillFeatures| (distinct terms); order by (-score, Hybrid rank) - stable and total.

Tokenisation is exactly the frozen retrieval tokenizer ``retrieval.bm25.terms`` (ASCII-letter-initial tokens of
length >= 3, lower-cased, 13-word stop list).  Its documented semantics - including that non-ASCII letters split
tokens - are preserved; changing them would be a new lexical version.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from ..common import digest
from ..retrieval.bm25 import terms
from ..retrieval.candidate_store import CandidateRecord
from ..selection.body_evidence import EvidenceSelection
from ..selection.rag_selector import SelectionResult
from .decision_trace import DecisionTrace

VERSION = "jev-bah-h2a-lexical-baseline-2"
METHOD = "H2A_LEX_V2"
EvidenceProvider = Callable[[str, str], tuple[EvidenceSelection, str]]


@dataclass(frozen=True)
class QueryFeatures:
    terms: frozenset
    source: str = "query"


@dataclass(frozen=True)
class SkillFeatures:
    candidate_id: str
    terms: frozenset
    provenance: tuple          # ({field, sha256, start, end}, ...)
    empty: bool


def query_features(query: str) -> QueryFeatures:
    if not isinstance(query, str):
        raise TypeError("query text required")
    return QueryFeatures(frozenset(terms(query)))


def skill_features(candidate_id: str, metadata: Mapping, selection: EvidenceSelection, body: str) -> SkillFeatures:
    """Skill-only features.  The signature has no query parameter on purpose: nothing query-derived can enter here."""
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("candidate id required")
    name, description = metadata.get("name", ""), metadata.get("description", "")
    if not isinstance(name, str) or not isinstance(description, str):
        raise ValueError("public skill metadata {name, description} must be text")
    if selection.candidate_id != candidate_id or not selection.verify(body):
        raise ValueError("EVIDENCE_NOT_VERIFIED_AGAINST_SOURCE")
    provenance = (
        {"field": "name", "sha256": digest(name), "start": 0, "end": len(name)},
        {"field": "description", "sha256": digest(description), "start": 0, "end": len(description)},
        *({"field": "body", "sha256": selection.normalized_hash, "start": span.start, "end": span.end,
           "text_hash": span.text_hash} for span in selection.spans),
    )
    found = frozenset(terms(name + "\n" + description) + terms(selection.text))
    return SkillFeatures(candidate_id, found, provenance, empty=not found)


def verify_provenance(features: SkillFeatures, metadata: Mapping, selection: EvidenceSelection, body: str) -> bool:
    """Re-derive the skill terms from the recorded sources; any term from elsewhere (e.g. the query) fails."""
    return skill_features(features.candidate_id, metadata, selection, body) == features


class LexicalBaselineSelector:
    """H2A_LEX_V2: distinct query terms covered by skill name + description + shared body evidence; ties by Hybrid rank."""

    method = METHOD

    def __init__(self, evidence_provider: EvidenceProvider, metadata_by_id: Mapping[str, Mapping]):
        self.evidence_provider, self.metadata_by_id = evidence_provider, metadata_by_id

    def rank(self, query: str, candidates: CandidateRecord) -> list[dict]:
        wanted = query_features(query)
        rows = []
        for rank, candidate_id in enumerate(candidates.ids):
            selection, body = self.evidence_provider(candidate_id, query)
            features = skill_features(candidate_id, self.metadata_by_id[candidate_id], selection, body)
            matched = sorted(wanted.terms & features.terms)
            rows.append({"candidate_id": candidate_id, "hybrid_rank": rank + 1, "score": len(matched),
                         "matched_terms": matched, "skill_text_empty": features.empty})
        rows.sort(key=lambda row: (-row["score"], row["hybrid_rank"]))
        return rows

    def select(self, query: str, candidates: CandidateRecord) -> SelectionResult:
        trace = DecisionTrace(METHOD, VERSION, candidates.task_id, candidates.hash)
        if not candidates.ids:
            trace.finish("ABSTAIN_NO_CANDIDATES", (), "EMPTY_CANDIDATE_SET")
            return SelectionResult(candidates.task_id, (), (), (), METHOD, "ABSTAIN",
                                   evidence=({"decision_trace": trace.to_dict()},))
        rows = self.rank(query, candidates)
        trace.step("lexical_scores", query_terms=len(query_features(query).terms), rows=rows,
                   rule="score=|query terms ∩ skill terms|; order (-score, hybrid_rank)")
        ranked = tuple(row["candidate_id"] for row in rows)
        tie = sum(row["score"] == rows[0]["score"] for row in rows)
        trace.finish("SELECT_TOP_LEXICAL", ranked[:1],
                     "TOP_SCORE" if tie == 1 else f"TIE_{tie}_BROKEN_BY_HYBRID_RANK")
        return SelectionResult(candidates.task_id, candidates.ids, ranked[:1], ranked, METHOD,
                               evidence=({"decision_trace": trace.to_dict()},))
