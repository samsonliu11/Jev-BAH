"""Explicit research utility for set-valued outputs; not part of the single-choice active arm."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..evaluation.gold_semantics import GoldSemantics


@dataclass(frozen=True)
class SkillSetDecision:
    selected: tuple[str, ...]
    abstained: bool
    reason: str


class SkillSetSelector:
    def select(self, ranked_candidates: Iterable[str], *, max_skills: int = 1,
               semantics: GoldSemantics = GoldSemantics.UNRESOLVED) -> SkillSetDecision:
        candidates = tuple(dict.fromkeys(ranked_candidates))
        if max_skills < 1 or max_skills > len(candidates):
            raise ValueError("invalid skill-set bound")
        if semantics is GoldSemantics.UNRESOLVED and max_skills > 1:
            return SkillSetDecision((), True, "GOLD_SEMANTICS_UNRESOLVED")
        return SkillSetDecision(candidates[:max_skills], False, "FIXED_CANDIDATE_SELECTION")

