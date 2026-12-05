import numpy as np

from jev_bah.controller.calibration import CalibrationBinding
from jev_bah.controller.decision_gate import Action, DecisionGate
from jev_bah.retrieval.bm25 import FrozenBM25, SkillDocument
from jev_bah.retrieval.candidate_store import CandidateStore
from jev_bah.retrieval.dense import LocalDenseRetriever
from jev_bah.retrieval.hybrid import HybridRRF
from jev_bah.runtime.runner import V9Runner


def encoder(texts):
    return np.asarray([[text.lower().count("python") + 0.1, text.lower().count("react") + 0.1]
                       for text in texts], dtype=np.float32)


def test_mock_three_arm_runtime_keeps_candidates(tmp_path):
    docs = [SkillDocument("a", "python", "database"), SkillDocument("b", "react", "ui")]
    hybrid = HybridRRF(FrozenBM25(docs), LocalDenseRetriever(docs, encoder=encoder), depth=2)
    store = CandidateStore(tmp_path, {"Hybrid": hybrid}, cutoff=10)
    gate = DecisionGate(CalibrationBinding("NOT_MEASURED"), shadow_only=True)
    runner = V9Runner(store, gate)
    one = runner.run("q", "python", proposed_action=Action.RAG_ONLY)
    two = runner.run("q", "python", proposed_action=Action.JEV_RERANK)
    assert one["candidate_hash"] == two["candidate_hash"]
    assert two["gate"]["action"] is Action.RAG_ONLY
    assert one["paid_requests"] == two["paid_requests"] == 0

