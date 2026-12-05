from jev_bah.evaluation.gold_semantics import GoldLabel, GoldSemantics
from jev_bah.selection.skill_set_selector import SkillSetSelector


def test_alternative_and_required_semantics_differ():
    alternatives = GoldLabel(frozenset({"a", "b"}), GoldSemantics.ALTERNATIVES)
    required = GoldLabel(frozenset({"a", "b"}), GoldSemantics.REQUIRED_SET)
    assert alternatives.accepted_sets() == (frozenset({"a"}), frozenset({"b"}))
    assert required.accepted_sets() == (frozenset({"a", "b"}),)


def test_unresolved_multiskill_abstains():
    result = SkillSetSelector().select(["a", "b"], max_skills=2, semantics=GoldSemantics.UNRESOLVED)
    assert result.abstained and not result.selected


def test_resolved_multiskill_is_bounded_to_candidates():
    result = SkillSetSelector().select(["a", "b", "c"], max_skills=2, semantics=GoldSemantics.REQUIRED_SET)
    assert result.selected == ("a", "b")

