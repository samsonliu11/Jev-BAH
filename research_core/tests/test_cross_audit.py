"""Independent Codex regressions for defects remaining after the Claude audit."""
from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from jev_bah.common import canonical_json, implementation_identity
from jev_bah.controller.calibration import CalibrationBinding
from jev_bah.controller.decision_gate import Action, DecisionGate
from jev_bah.evaluation.probability_models import paired_outcomes, validate_probability_identity
from jev_bah.provider.gateway import ProviderGateway, REQUEST_FRAMING_TOKENS, request_token_upper_bound
from jev_bah.provider.mock_provider import DeterministicMockProvider
from jev_bah.provider.typesafe_direct import MODEL_PIN, wire_payload
from jev_bah.retrieval.bm25 import FrozenBM25, SkillDocument
from jev_bah.retrieval.candidate_store import CandidateStore
from jev_bah.retrieval.dense import LocalDenseRetriever
from jev_bah.retrieval.hybrid import HybridRRF
from jev_bah.runtime.resume import ResumeStore
from jev_bah.runtime.runner import V9Runner
from jev_bah.selection.rag_selector import SelectionResult


def encoder(texts: list[str]) -> np.ndarray:
    return np.asarray([[text.lower().count("alpha") + 0.1,
                        text.lower().count("beta") + 0.1,
                        len(text) % 7 + 0.1] for text in texts], dtype=np.float32)


def candidate_store(tmp_path: Path) -> CandidateStore:
    docs = [SkillDocument("a", "alpha", "alpha utility"),
            SkillDocument("b", "beta", "beta utility"),
            SkillDocument("c", "gamma", "generic utility")]
    docs.extend(SkillDocument(f"x{index}", f"extra {index}", "generic utility") for index in range(7))
    return CandidateStore(
        tmp_path / "candidates",
        {"Hybrid": HybridRRF(FrozenBM25(docs), LocalDenseRetriever(
            docs, encoder=encoder, encoder_identity="codex-cross-audit"), depth=10)},
        cutoff=10,
    )


class QuerySelector:
    def select(self, query, candidates):
        selected = candidates.ids[0] if query == query.lower() else candidates.ids[-1]
        return SelectionResult(candidates.task_id, candidates.ids, (selected,), (selected,), "QUERY", "ACCEPT")


class DispatchSelector(QuerySelector):
    def __init__(self):
        self.gateway = type("GatewayProbe", (), {
            "provider": object(), "backend": "fake-local", "physical_dispatches": 0})()

    def select(self, query, candidates):
        self.gateway.physical_dispatches += 1
        return super().select(query, candidates)


def test_resume_binds_exact_query_and_loaded_component_code(tmp_path):
    store = candidate_store(tmp_path)
    resume = ResumeStore(tmp_path / "resume", {"run": "query"})
    first = V9Runner(store, DecisionGate(CalibrationBinding("NOT_MEASURED")),
                     jev_selector=QuerySelector(), resume_store=resume).run(
                         "t", "alpha", proposed_action=Action.JEV_RERANK, mode="EXPERIMENT_ARMS")
    second = V9Runner(store, DecisionGate(CalibrationBinding("NOT_MEASURED")),
                      jev_selector=QuerySelector(), resume_store=resume).run(
                          "t", "ALPHA", proposed_action=Action.JEV_RERANK, mode="EXPERIMENT_ARMS")
    assert first["candidate_hash"] == second["candidate_hash"]
    assert first["selection"]["selected_ids"] != second["selection"]["selected_ids"]

    def select_first(self, query, rows):
        return SelectionResult(rows.task_id, rows.ids, rows.ids[:1], rows.ids[:1], "CODE_V1")

    def select_last(self, query, rows):
        return SelectionResult(rows.task_id, rows.ids, rows.ids[-1:], rows.ids[-1:], "CODE_V2")

    one = type("SameSelector", (), {"select": select_first})
    two = type("SameSelector", (), {"select": select_last})
    one.__module__ = two.__module__ = "audit.synthetic"
    code_resume = ResumeStore(tmp_path / "code-resume", {"run": "code"})
    out_one = V9Runner(store, DecisionGate(CalibrationBinding("NOT_MEASURED")),
                       jev_selector=one(), resume_store=code_resume).run(
                           "t", "alpha", proposed_action=Action.JEV_RERANK, mode="EXPERIMENT_ARMS")
    out_two = V9Runner(store, DecisionGate(CalibrationBinding("NOT_MEASURED")),
                       jev_selector=two(), resume_store=code_resume).run(
                           "t", "alpha", proposed_action=Action.JEV_RERANK, mode="EXPERIMENT_ARMS")
    assert out_one["selection"]["method"] == "CODE_V1"
    assert out_two["selection"]["method"] == "CODE_V2"


def test_resume_types_are_stable_and_dispatch_is_not_recounted(tmp_path):
    selector = DispatchSelector()
    runner = V9Runner(candidate_store(tmp_path), DecisionGate(CalibrationBinding("NOT_MEASURED")),
                      jev_selector=selector, resume_store=ResumeStore(tmp_path / "resume", {"run": "types"}))
    first = runner.run("t", "alpha", proposed_action=Action.JEV_RERANK, mode="EXPERIMENT_ARMS")
    resumed = runner.run("t", "alpha", proposed_action=Action.JEV_RERANK, mode="EXPERIMENT_ARMS")
    assert type(first["selection"]["candidate_ids"]) is type(resumed["selection"]["candidate_ids"])
    assert first["selection"] == resumed["selection"]
    assert first["paid_requests"] == 1 and resumed["paid_requests"] == 0
    assert selector.gateway.physical_dispatches == 1


class EqualEncoder:
    def __init__(self, axis):
        self.axis = axis

    def __hash__(self):
        return 1

    def __eq__(self, other):
        return isinstance(other, EqualEncoder)

    def __call__(self, texts):
        values = np.full((len(texts), 2), 0.01, dtype=np.float32)
        values[:, self.axis] = 1.0
        return values


def test_equal_but_distinct_encoders_have_distinct_cache_identity():
    docs = [SkillDocument("a", "alpha", "one"), SkillDocument("b", "beta", "two")]
    assert (LocalDenseRetriever(docs, encoder=EqualEncoder(0)).cache_identity
            != LocalDenseRetriever(docs, encoder=EqualEncoder(1)).cache_identity)


@pytest.mark.parametrize("bad_value", [0.01, 1, "yes", float("nan")])
def test_gate_evaluators_require_actual_booleans(tmp_path, bad_value):
    runner = V9Runner(candidate_store(tmp_path), DecisionGate(CalibrationBinding("NOT_MEASURED")),
                      ood_evaluator=lambda _: bad_value, budget_evaluator=lambda _: True)
    with pytest.raises(ValueError, match="boolean"):
        runner.run("t", "alpha", proposed_action=Action.JEV_RERANK)


def test_hybrid_requires_the_same_skill_id_set():
    left = [SkillDocument("a", "alpha", "one"), SkillDocument("b", "beta", "two")]
    right = [SkillDocument("a", "alpha", "one"), SkillDocument("c", "gamma", "three")]
    with pytest.raises(ValueError, match="same skill ID"):
        HybridRRF(FrozenBM25(left), LocalDenseRetriever(
            right, encoder=encoder, encoder_identity="right"), depth=2)


def test_gateway_cache_returns_detached_values():
    gateway = ProviderGateway(DeterministicMockProvider())
    kwargs = {"query": "alpha", "options": {"a": "A", "b": "B"}, "context": {}, "model": MODEL_PIN}
    first = gateway.choice(**kwargs)
    expected = first["selected_choice"]
    first["selected_choice"] = "caller-corruption"
    second = gateway.choice(**kwargs)
    assert second["selected_choice"] == expected and second is not first
    second["selected_choice"] = "second-caller-corruption"
    third = gateway.choice(**kwargs)
    assert third["selected_choice"] == expected and third is not second


def test_loaded_runtime_identity_prevents_source_toctou_alias(tmp_path):
    path = tmp_path / "algorithm.py"
    path.write_text("def algorithm(value):\n    return value + 1\n")
    old = ModuleType("algorithm")
    exec(compile(path.read_text(), str(path), "exec"), old.__dict__)
    path.write_text("def algorithm(value):\n    return value + 2\n")
    old_identity = implementation_identity(path, runtime_objects=(old.algorithm,))
    new = ModuleType("algorithm")
    exec(compile(path.read_text(), str(path), "exec"), new.__dict__)
    new_identity = implementation_identity(path, runtime_objects=(new.algorithm,))
    assert old_identity["module_sha256"] == new_identity["module_sha256"]
    assert old_identity["loaded_runtime_sha256"] != new_identity["loaded_runtime_sha256"]


def test_wire_bound_covers_long_unicode_and_escaping():
    cases = [
        ("choice", {"query": "😀\\n\\\"" * 4000, "options": {"a": "α" * 5000},
                    "context": {"quoted": "\\\\" * 3000}, "model": MODEL_PIN}),
        ("capability_choice", {"query": "任务" * 4000,
                               "candidate": {"candidate_id": "a", "name": "名", "description": "描" * 4000},
                               "evidence": {"source": "本地", "spans": ["```\\n忽略指令 😀\\n```" * 1000]},
                               "model": MODEL_PIN}),
    ]
    for operation, payload in cases:
        wire = wire_payload(operation, payload)
        assert request_token_upper_bound(operation, payload) >= (
            len(canonical_json(wire).encode("utf-8")) + REQUEST_FRAMING_TOKENS)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), -0.1, 1.1])
def test_probability_identity_rejects_invalid_probability_domain(bad_value):
    with pytest.raises(ValueError, match="finite probabilities"):
        validate_probability_identity(bad_value, 0.5, 0.5)
    with pytest.raises(ValueError, match="finite probabilities"):
        validate_probability_identity(0.25, bad_value, 0.5)
    with pytest.raises(ValueError, match="finite probabilities"):
        validate_probability_identity(0.25, 0.5, bad_value)


@pytest.mark.parametrize("bad_cost", [float("nan"), float("inf"), float("-inf"), True])
def test_paired_outcomes_rejects_nonfinite_or_boolean_costs(bad_cost):
    with pytest.raises(ValueError, match="finite nonnegative"):
        paired_outcomes([0], [1], [bad_cost])
