import pytest

from jev_bah.provider.gateway import PaidCallBlocked, ProviderGateway
from jev_bah.provider.mock_provider import DeterministicMockProvider
from jev_bah.provider.typesafe_direct import TypeSafeDirectProvider
from jev_bah.retrieval.candidate_store import CandidateRecord
from jev_bah.selection.jev_choice import JevChoiceSelector


def record():
    return CandidateRecord("Hybrid", "q", ("a", "b"), (1.0, 0.9), 20, "repr")


def test_choice_returns_one_fixed_candidate():
    provider = DeterministicMockProvider()
    selector = JevChoiceSelector(ProviderGateway(provider), {"a": "python database", "b": "react ui"})
    result = selector.select("need python", record())
    assert result.selected_ids == ("a",) and result.candidate_ids == record().ids
    assert result.ranked_ids == ("a",)


@pytest.mark.parametrize("key", ["gold", "gold_ids", "qrels", "official_answer", "target"])
def test_gold_context_is_rejected(key):
    selector = JevChoiceSelector(ProviderGateway(DeterministicMockProvider()), {"a": "x", "b": "y"})
    with pytest.raises(ValueError, match="GOLD"):
        selector.select("query", record(), context={key: ["a"]})


def test_unknown_provider_selection_fails_closed():
    class Bad(DeterministicMockProvider):
        def choice(self, **kwargs): return {"selected_choice": "outside"}
    selector = JevChoiceSelector(ProviderGateway(Bad()), {"a": "x", "b": "y"})
    with pytest.raises(ValueError, match="outside"):
        selector.select("query", record())


def test_paid_provider_is_blocked():
    gateway = ProviderGateway(TypeSafeDirectProvider(), paid_api_allowed=False)
    with pytest.raises(PaidCallBlocked):
        gateway.choice(query="q", options={"a": "x"}, context={}, model="jev-1.14.0")

