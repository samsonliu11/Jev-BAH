import json

import pytest

from jev_bah.retrieval.candidate_store import CandidateStore


class Retriever:
    metadata = {"version": 1}

    def __init__(self):
        self.calls = 0

    def rank(self, query, k):
        self.calls += 1
        ids = ["a", "b"][:k]
        return ids, {"a": 1.0, "b": 0.5}


def test_candidate_store_reuses_content_addressed_record(tmp_path):
    retriever = Retriever()
    store = CandidateStore(tmp_path, {"Hybrid": retriever}, cutoff=10)
    one = store.get("Hybrid", "q1", "query")
    two = store.get("Hybrid", "q1", "query")
    assert one == two and one.hash == two.hash and retriever.calls == 1


def test_candidate_store_detects_mutation(tmp_path):
    store = CandidateStore(tmp_path, {"Hybrid": Retriever()}, cutoff=10)
    store.get("Hybrid", "q1", "query")
    path = next(tmp_path.glob("*.json"))
    value = json.loads(path.read_text())
    value["record"]["ids"] = ["evil"]
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="changed"):
        store.get("Hybrid", "q1", "query")

