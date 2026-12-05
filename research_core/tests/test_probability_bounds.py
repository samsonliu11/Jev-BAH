import pytest

from jev_bah.evaluation.gold_semantics import GoldLabel, GoldSemantics
from jev_bah.evaluation.metrics import evaluate_prediction
from jev_bah.evaluation.oracle_bounds import oracle_bounds
from jev_bah.evaluation.probability_models import (paired_outcomes, selection_decomposition,
                                                   validate_probability_identity)


def test_three_oracles_are_distinct():
    gold = GoldLabel(frozenset({"a", "b"}), GoldSemantics.REQUIRED_SET)
    assert oracle_bounds({"a"}, gold) == {"oracle_any_hit": 1, "oracle_full_coverage": 0,
                                         "oracle_acceptable_set": 0}


def test_alternative_acceptable_oracle_uses_any():
    gold = GoldLabel(frozenset({"a", "b"}), GoldSemantics.ALTERNATIVES)
    assert oracle_bounds({"b", "x"}, gold)["oracle_acceptable_set"] == 1


def test_unresolved_oracle_is_not_fabricated():
    gold = GoldLabel(frozenset({"a", "b"}), GoldSemantics.UNRESOLVED)
    assert oracle_bounds({"a", "b"}, gold)["oracle_acceptable_set"] is None


def test_final_accuracy_obeys_oracle_upper_bound():
    gold = GoldLabel(frozenset({"a"}), GoldSemantics.ALTERNATIVES)
    metrics = evaluate_prediction(["a", "b"], ["b"], ["b", "a"], gold)
    assert metrics["strict_hit_at_1"] <= metrics["oracle_any_hit"]


def test_probability_identity_from_observations():
    result = selection_decomposition([{"reachable": 1, "correct": 1}, {"reachable": 1, "correct": 0},
                                      {"reachable": 0, "correct": 0}])
    assert result["overall_accuracy"] == pytest.approx(result["p_h"] * result["p_j_given_reachable"])


def test_probability_identity_guard_rejects_inconsistent_external_terms():
    with pytest.raises(ValueError, match="identity"):
        validate_probability_identity(0.6, 0.5, 0.5)


def test_missing_live_data_stays_not_measured():
    assert selection_decomposition([])["p_j_given_reachable"] == "NOT_MEASURED"


def test_rescue_and_regression_are_both_reported():
    result = paired_outcomes([1, 1, 0, 0], [1, 0, 1, 0])
    assert result["rag_wrong_jev_correct"] == result["rag_correct_jev_wrong"] == 1
    assert result["net_corrected_tasks"] == 0

