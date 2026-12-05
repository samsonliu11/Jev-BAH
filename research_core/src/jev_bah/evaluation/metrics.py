from __future__ import annotations

from .gold_semantics import GoldLabel, GoldSemantics
from .oracle_bounds import oracle_bounds


def evaluate_prediction(candidate_ids: list[str] | tuple[str, ...], selected_ids: list[str] | tuple[str, ...],
                        ranked_ids: list[str] | tuple[str, ...], gold: GoldLabel, *, accepted: bool = True,
                        known_ids: set[str] | frozenset[str] | None = None) -> dict:
    candidates, selected, ranked = set(candidate_ids), set(selected_ids), list(ranked_ids)
    if len(candidates) != len(candidate_ids) or len(selected) != len(selected_ids):
        raise ValueError("unique candidate and selection sets required")
    if not selected <= candidates or not set(ranked) <= candidates:
        raise ValueError("selection outside candidate universe")
    if known_ids is not None:
        gold.validate_against(known_ids)
    bounds = oracle_bounds(candidates, gold)
    intersection = len(selected & gold.ids) if accepted else 0
    official_hit = int(accepted and bool(ranked) and ranked[0] in gold.ids)
    exact = None
    if gold.semantics is not GoldSemantics.UNRESOLVED:
        exact = int(accepted and frozenset(selected) in gold.accepted_sets())
    hit = official_hit
    if hit > bounds["oracle_any_hit"]:
        raise ValueError("retrieval any-hit upper bound violated")
    if exact is not None and bounds["oracle_acceptable_set"] is not None and exact > bounds["oracle_acceptable_set"]:
        raise ValueError("semantics oracle upper bound violated")
    conditional = (None if bounds["oracle_acceptable_set"] in (None, 0) else exact)
    oracle_for_gap = bounds["oracle_acceptable_set"]
    if oracle_for_gap is None:
        oracle_for_gap = bounds["oracle_any_hit"]
    return {**bounds, "strict_hit_at_1": hit, "official_alternative_hit_at_1": official_hit,
            "required_set_exact_success": exact if gold.semantics is GoldSemantics.REQUIRED_SET else None,
            "candidate_any_hit": bounds["oracle_any_hit"],
            "candidate_full_coverage": bounds["oracle_full_coverage"],
            "candidate_recall": len(candidates & gold.ids) / len(gold.ids),
            "candidate_count": len(candidates), "selected_full_coverage": int(accepted and gold.ids <= selected),
            "exact_set_match": exact, "set_precision": intersection / len(selected) if selected else 0.0,
            "set_recall": intersection / len(gold.ids),
            "set_f1": 2 * intersection / (len(selected) + len(gold.ids)) if selected or gold.ids else 0.0,
            "false_positive": len(selected - gold.ids) if accepted else 0,
            "false_negative": len(gold.ids - selected) if accepted else len(gold.ids),
            "conditional_selection_accuracy": conditional,
            "candidate_oracle_gap": oracle_for_gap - (exact or 0)}

