from __future__ import annotations

from dataclasses import dataclass

from ..retrieval.candidate_store import CandidateRecord


@dataclass(frozen=True)
class SelectionResult:
    task_id: str
    candidate_ids: tuple[str, ...]
    selected_ids: tuple[str, ...]
    ranked_ids: tuple[str, ...]
    method: str
    status: str = "ACCEPT"
    evidence: tuple[dict, ...] = ()


class RAGSelector:
    def select(self, candidates: CandidateRecord) -> SelectionResult:
        if not candidates.ids:
            return SelectionResult(candidates.task_id, (), (), (), "RAG_ONLY", "ABSTAIN")
        return SelectionResult(candidates.task_id, candidates.ids, candidates.ids[:1], candidates.ids,
                               "RAG_ONLY")

