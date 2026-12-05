from __future__ import annotations

from .gold_semantics import GoldLabel, GoldSemantics


def oracle_bounds(candidates: set[str], gold: GoldLabel) -> dict:
    if not isinstance(candidates, set) or any(not isinstance(sid, str) or not sid for sid in candidates):
        raise ValueError("candidate ID set required")
    any_hit = int(bool(candidates & gold.ids))
    full = int(gold.ids <= candidates)
    accepted = gold.accepted_sets()
    acceptable = None if gold.semantics is GoldSemantics.UNRESOLVED else int(any(a <= candidates for a in accepted))
    return {"oracle_any_hit": any_hit, "oracle_full_coverage": full,
            "oracle_acceptable_set": acceptable}


def single_choice_oracle(candidates: set[str], gold: GoldLabel) -> int | None:
    if gold.semantics is GoldSemantics.UNRESOLVED:
        return None
    return int(len(gold.ids) == 1 and gold.ids <= candidates)

