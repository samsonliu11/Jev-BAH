from __future__ import annotations

import math

from .gold_semantics import GoldLabel, GoldSemantics
from .metrics import evaluate_prediction


def validate_probability_identity(overall: float, p_h: float, p_j: float | None) -> None:
    """Fail closed when independently supplied probability terms do not compose."""
    values = (overall, p_h) if p_j is None else (overall, p_h, p_j)
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
           for value in values):
        raise ValueError("finite probabilities in [0,1] required")
    if p_j is not None and abs(overall - p_h * p_j) > 1e-12:
        raise ValueError("conditional probability identity violated")


def selection_decomposition(rows: list[dict], semantics: GoldSemantics | None = None) -> dict:
    """Compute pH, pJ and pH*pJ only from observed paired records."""
    if not rows:
        return {"p_h": "NOT_MEASURED", "p_j_given_reachable": "NOT_MEASURED",
                "overall_accuracy": "NOT_MEASURED"}
    normalized = []
    for row in rows:
        if {"candidate_ids", "selected_ids", "ranked_ids", "gold"} <= set(row):
            gold = row["gold"]
            if not isinstance(gold, GoldLabel):
                raise ValueError("GoldLabel required")
            if semantics is not None and gold.semantics is not semantics:
                raise ValueError("mixed gold semantics")
            metrics = evaluate_prediction(row["candidate_ids"], row["selected_ids"], row["ranked_ids"], gold,
                                          accepted=row.get("accepted", True))
            normalized.append({"reachable": metrics["oracle_acceptable_set"],
                               "correct": metrics["exact_set_match"]})
        else:
            if row.get("reachable") not in (0, 1) or row.get("correct") not in (0, 1):
                raise ValueError("binary decomposition rows required")
            normalized.append({"reachable": row["reachable"], "correct": row["correct"]})
    reachable = [r for r in normalized if r["reachable"]]
    p_h = len(reachable) / len(rows)
    p_j = sum(r["correct"] for r in reachable) / len(reachable) if reachable else None
    overall = sum(r["correct"] for r in normalized) / len(rows)
    if any(r["correct"] and not r["reachable"] for r in normalized):
        raise ValueError("correct output cannot exceed the declared-semantics oracle")
    validate_probability_identity(overall, p_h, p_j)
    return {"p_h": p_h, "p_j_given_reachable": p_j, "overall_accuracy": overall}


def paired_outcomes(rag: list[int], jev: list[int], costs: list[float] | None = None) -> dict:
    if len(rag) != len(jev) or not rag:
        raise ValueError("paired observations required")
    if any(value not in (0, 1) for value in [*rag, *jev]):
        raise ValueError("binary paired outcomes required")
    if costs is not None and (len(costs) != len(rag) or any(
            type(c) not in (int, float) or not math.isfinite(c) or c < 0 for c in costs)):
        raise ValueError("finite nonnegative aligned costs required")
    cells = {"rag_correct_jev_correct": 0, "rag_correct_jev_wrong": 0,
             "rag_wrong_jev_correct": 0, "rag_wrong_jev_wrong": 0}
    for r, j in zip(rag, jev):
        key = ("rag_correct_" if r else "rag_wrong_") + ("jev_correct" if j else "jev_wrong")
        cells[key] += 1
    rescue = cells["rag_wrong_jev_correct"]
    regression = cells["rag_correct_jev_wrong"]
    net = rescue - regression
    added = sum(costs or [0.0] * len(rag))
    return {**cells, "jev_rescue_rate": rescue / len(rag), "jev_regression_rate": regression / len(rag),
            "net_corrected_tasks": net, "added_cost_per_net_correction": added / net if net > 0 else None}

