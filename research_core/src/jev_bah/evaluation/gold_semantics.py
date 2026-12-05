from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GoldSemantics(str, Enum):
    ALTERNATIVES = "ALTERNATIVES"
    REQUIRED_SET = "REQUIRED_SET"
    ACCEPTABLE_SETS = "ACCEPTABLE_SETS"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class GoldLabel:
    ids: frozenset[str]
    semantics: GoldSemantics
    acceptable_sets: tuple[frozenset[str], ...] = ()

    def __post_init__(self):
        if not isinstance(self.semantics, GoldSemantics):
            raise ValueError("declared GoldSemantics required")
        if not self.ids or any(not isinstance(sid, str) or not sid for sid in self.ids):
            raise ValueError("nonempty string gold IDs required")
        if self.semantics is GoldSemantics.ACCEPTABLE_SETS:
            if not self.acceptable_sets or any(not group for group in self.acceptable_sets):
                raise ValueError("nonempty acceptable sets required")
        elif self.acceptable_sets:
            raise ValueError("acceptable sets only belong to ACCEPTABLE_SETS semantics")

    def accepted_sets(self) -> tuple[frozenset[str], ...]:
        if self.semantics is GoldSemantics.ALTERNATIVES:
            return tuple(frozenset((sid,)) for sid in sorted(self.ids))
        if self.semantics is GoldSemantics.REQUIRED_SET:
            return (self.ids,)
        if self.semantics is GoldSemantics.ACCEPTABLE_SETS:
            if not self.acceptable_sets:
                raise ValueError("acceptable sets required")
            return self.acceptable_sets
        return ()

    def validate_against(self, known_ids: set[str] | frozenset[str]) -> None:
        known = set(known_ids)
        referenced = set(self.ids)
        for group in self.acceptable_sets:
            referenced.update(group)
        unknown = referenced - known
        if unknown:
            raise ValueError("gold IDs absent from corpus: " + ",".join(sorted(unknown)))

