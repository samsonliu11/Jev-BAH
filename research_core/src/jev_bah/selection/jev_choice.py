"""Single Jev Choice on a fixed candidate universe; not a listwise ranking."""
from __future__ import annotations

from typing import Mapping

from ..controller.budget_guard import INPUT_CONTEXT_CEILING
from ..provider.gateway import ProviderGateway, request_token_upper_bound
from ..retrieval.candidate_store import CandidateRecord
from .rag_selector import SelectionResult

FORBIDDEN_INPUT_KEYS = {"gold", "goldids", "goldpaths", "labels", "qrels", "officialanswer", "target",
                        "answer", "expected", "relevantskillids", "skillids"}


def _normalized_key(value) -> str:
    return "".join(character for character in str(value).casefold() if character.isalnum())


def validate_public_context(context: Mapping | None) -> dict:
    value = dict(context or {})
    found = set()
    def walk(item):
        if isinstance(item, Mapping):
            for key, child in item.items():
                normalized = _normalized_key(key)
                if normalized in FORBIDDEN_INPUT_KEYS or normalized.startswith("gold") or "qrel" in normalized:
                    found.add(str(key))
                walk(child)
        elif isinstance(item, (list, tuple, set)):
            for child in item:
                walk(child)
    walk(value)
    if found:
        raise ValueError("GOLD_DERIVED_CONTEXT_FORBIDDEN:" + ",".join(sorted(found)))
    return value


class JevChoiceSelector:
    def __init__(self, gateway: ProviderGateway, skill_metadata: Mapping[str, str], *, model: str = "jev-1.14.0"):
        if model != "jev-1.14.0":
            raise ValueError("unversioned or unpinned Jev model refused")
        self.gateway, self.skill_metadata, self.model = gateway, skill_metadata, model

    def select(self, query: str, candidates: CandidateRecord, *, context: Mapping | None = None) -> SelectionResult:
        if not candidates.ids or len(candidates.ids) > candidates.cutoff:
            raise ValueError("bounded nonempty candidate set required")
        if not set(candidates.ids) <= set(self.skill_metadata):
            raise ValueError("unknown candidate")
        public = validate_public_context(context)
        options = {sid: self.skill_metadata[sid] for sid in candidates.ids}
        request = {"query": query, "options": options, "context": public, "model": self.model}
        if request_token_upper_bound("choice", request) > INPUT_CONTEXT_CEILING:
            raise ValueError("Choice request exceeds conservative 32k question guard")
        answer = self.gateway.choice(**request)
        if answer.get("model", self.model) != self.model:
            raise ValueError("provider response model mismatch")
        selected = answer.get("selected_choice")
        if not isinstance(selected, str) or selected not in options:
            raise ValueError("provider selected outside fixed candidates")
        return SelectionResult(candidates.task_id, candidates.ids, (selected,), (selected,), "JEV_CHOICE",
                               evidence=({"provider": self.gateway.backend, "model": self.model,
                                          "logical_calls": 1, "ranking_semantics": "single choice, not listwise",
                                          "candidate_hash": candidates.hash},))

