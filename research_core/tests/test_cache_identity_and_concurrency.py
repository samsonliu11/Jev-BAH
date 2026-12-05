from __future__ import annotations

import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
import pytest

from jev_bah.common import digest
from jev_bah.retrieval.bm25 import FrozenBM25, SkillDocument
from jev_bah.retrieval.candidate_store import CandidateStore
from jev_bah.retrieval.dense import LocalDenseRetriever
from jev_bah.retrieval.hybrid import HybridRRF
from jev_bah.runtime.resume import ResponseJournal, ResumeStore


class QueryRetriever:
    ids = ("a", "b")
    metadata = {"version": 1}

    def __init__(self, counter=None, fail: bool = False):
        self.counter = counter
        self.fail = fail
        self.calls = 0

    def rank(self, query, k):
        self.calls += 1
        if self.counter is not None:
            with self.counter.get_lock():
                self.counter.value += 1
        if self.fail:
            raise RuntimeError("injected retrieval failure")
        first = "a" if "alpha" in query else "b"
        second = "b" if first == "a" else "a"
        ids = [first, second][:k]
        return ids, {first: 1.0, second: 0.5}


def dense_encoder(texts):
    return np.asarray([[text.lower().count("python") + 0.001,
                        text.lower().count("javascript") + 0.001] for text in texts], dtype=np.float32)


class OpaqueDenseEncoder:
    def __call__(self, texts):
        return dense_encoder(texts)


def _reseal(envelope: dict) -> None:
    payload = {key: envelope[key] for key in ("schema_version", "identity", "record")}
    envelope["checksum"] = digest(payload)


def _candidate_worker(directory, barrier, counter, output, query="alpha"):
    try:
        store = CandidateStore(directory, {"BM25": QueryRetriever(counter)}, cutoff=10)
        barrier.wait(timeout=10)
        record = store.get("BM25", "task", query)
        output.put(("ok", record.ids, record.hash))
    except Exception as error:  # pragma: no cover - returned to parent for a useful assertion
        output.put(("error", type(error).__name__, str(error)))


def _journal_worker(directory, barrier, output, answer):
    try:
        journal = ResponseJournal(directory, {"run": "concurrency"})
        barrier.wait(timeout=10)
        journal.put("ab" * 32, answer)
        output.put(("ok", answer))
    except Exception as error:  # pragma: no cover - returned to parent for a useful assertion
        output.put(("error", type(error).__name__, str(error)))


def _resume_worker(directory, barrier, output, result):
    try:
        store = ResumeStore(directory, {"run": "concurrency"})
        barrier.wait(timeout=10)
        store.put("task", "B2", result)
        output.put(("ok", result))
    except Exception as error:  # pragma: no cover - returned to parent for a useful assertion
        output.put(("error", type(error).__name__, str(error)))


def _dense_worker(directory, barrier, output):
    try:
        documents = [SkillDocument("a", "Python", "python"),
                     SkillDocument("b", "JavaScript", "javascript")]
        retriever = LocalDenseRetriever(documents, encoder=dense_encoder,
                                        encoder_identity="multiprocess-fixture-v1")
        store = CandidateStore(directory, {"Dense": retriever}, cutoff=10)
        barrier.wait(timeout=10)
        record = store.get("Dense", "task", "python")
        output.put(("ok", record.ids, record.retriever_identity_hash))
    except Exception as error:  # pragma: no cover - returned to parent for a useful assertion
        output.put(("error", type(error).__name__, str(error)))


def _undeclared_dense_identity_worker(output):
    documents = [SkillDocument("a", "Python", "python")]
    retriever = LocalDenseRetriever(documents, encoder=OpaqueDenseEncoder())
    output.put(retriever.cache_identity["encoder_identity"])


def test_query_transplant_is_rejected(tmp_path):
    store = CandidateStore(tmp_path, {"Hybrid": QueryRetriever()}, cutoff=10)
    alpha = store.get("Hybrid", "task", "alpha")
    beta = store.get("Hybrid", "task", "beta")
    assert alpha.ids != beta.ids
    shutil.copyfile(store._path("Hybrid", "task", "alpha"),
                    store._path("Hybrid", "task", "beta"))
    with pytest.raises(ValueError, match="identity"):
        store.get("Hybrid", "task", "beta")


@pytest.mark.parametrize("field", [
    "method", "task_id", "query_hash", "cutoff", "representation_hash",
    "retriever_identity_hash", "corpus_identity_hash", "candidate_config_hash",
    "freeze_identity_hash",
])
def test_identity_tamper_is_rejected_even_after_checksum_recomputed(tmp_path, field):
    store = CandidateStore(tmp_path, {"Hybrid": QueryRetriever()}, cutoff=10)
    store.get("Hybrid", "task", "alpha")
    path = store._path("Hybrid", "task", "alpha")
    envelope = json.loads(path.read_text())
    wrong = 30 if field == "cutoff" else "tampered"
    envelope["identity"][field] = wrong
    envelope["record"][field] = wrong
    _reseal(envelope)
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="identity"):
        store.get("Hybrid", "task", "alpha")


def test_legacy_or_missing_query_identity_is_rejected(tmp_path):
    store = CandidateStore(tmp_path, {"Hybrid": QueryRetriever()}, cutoff=10)
    record = store.get("Hybrid", "task", "alpha")
    legacy = {"record": {"method": record.method, "task_id": record.task_id,
                           "ids": list(record.ids), "scores": list(record.scores),
                           "cutoff": record.cutoff, "representation_hash": record.representation_hash,
                           "provenance": []}}
    legacy["checksum"] = digest(legacy["record"])
    store._path("Hybrid", "task", "alpha").write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="schema"):
        store.get("Hybrid", "task", "alpha")


def test_envelope_checksum_mismatch_and_valid_hit_behavior(tmp_path):
    retriever = QueryRetriever()
    store = CandidateStore(tmp_path, {"Hybrid": retriever}, cutoff=10)
    expected = store.get("Hybrid", "task", "alpha")
    assert store.get("Hybrid", "task", "alpha") == expected and retriever.calls == 1
    path = store._path("Hybrid", "task", "alpha")
    envelope = json.loads(path.read_text())
    envelope["record"]["ids"].reverse()
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="changed"):
        store.get("Hybrid", "task", "alpha")


def test_candidate_semantic_hash_retains_the_pre_envelope_contract(tmp_path):
    record = CandidateStore(tmp_path, {"Hybrid": QueryRetriever()}, cutoff=10).get(
        "Hybrid", "task", "alpha")
    assert record.hash == digest({
        "method": record.method,
        "task_id": record.task_id,
        "ids": record.ids,
        "scores": record.scores,
        "cutoff": record.cutoff,
        "representation_hash": record.representation_hash,
        "provenance": record.provenance,
    })


def test_bm25_identity_covers_id_name_and_indexed_description_only():
    base = FrozenBM25([SkillDocument("a", "Python", "x" * 500 + "tail")])
    changed_id = FrozenBM25([SkillDocument("b", "Python", "x" * 500 + "tail")])
    changed_name = FrozenBM25([SkillDocument("a", "Python tools", "x" * 500 + "tail")])
    changed_prefix = FrozenBM25([SkillDocument("a", "Python", "y" + "x" * 499 + "tail")])
    changed_unused_tail = FrozenBM25([SkillDocument("a", "Python", "x" * 500 + "different")])
    assert len({base.corpus_hash, changed_id.corpus_hash, changed_name.corpus_hash,
                changed_prefix.corpus_hash}) == 4
    assert base.corpus_hash == changed_unused_tail.corpus_hash


def test_bm25_same_size_corpus_change_invalidates_cache(tmp_path):
    first_docs = [SkillDocument("a", "Python", "python"), SkillDocument("b", "JavaScript", "javascript")]
    second_docs = [SkillDocument("a", "JavaScript", "javascript"), SkillDocument("b", "Python", "python")]
    first = FrozenBM25(first_docs); second = FrozenBM25(second_docs)
    old = CandidateStore(tmp_path, {"BM25": first}, cutoff=10).get("BM25", "task", "python")
    new = CandidateStore(tmp_path, {"BM25": second}, cutoff=10).get("BM25", "task", "python")
    assert old.ids != new.ids and new.ids == tuple(second.rank("python", 2)[0])


def test_dense_identity_covers_corpus_and_declared_encoder(tmp_path):
    first_docs = [SkillDocument("a", "Python", "python"), SkillDocument("b", "JavaScript", "javascript")]
    second_docs = [SkillDocument("a", "JavaScript", "javascript"), SkillDocument("b", "Python", "python")]
    first = LocalDenseRetriever(first_docs, encoder=dense_encoder, encoder_identity="fixture-v1")
    second = LocalDenseRetriever(second_docs, encoder=dense_encoder, encoder_identity="fixture-v1")
    different_encoder = LocalDenseRetriever(first_docs, encoder=dense_encoder, encoder_identity="fixture-v2")
    assert first.metadata == second.metadata == different_encoder.metadata
    assert first.corpus_hash != second.corpus_hash
    assert first.cache_identity != different_encoder.cache_identity
    old = CandidateStore(tmp_path, {"Dense": first}, cutoff=10).get("Dense", "task", "python")
    new = CandidateStore(tmp_path, {"Dense": second}, cutoff=10).get("Dense", "task", "python")
    assert old.ids != new.ids and new.ids == tuple(second.rank("python", 2)[0])


def test_undeclared_python_function_encoder_cache_is_not_shared_between_objects(tmp_path):
    docs = [SkillDocument("a", "Python", "python"), SkillDocument("b", "JavaScript", "javascript")]
    one = LocalDenseRetriever(docs, encoder=lambda values: dense_encoder(values))
    two = LocalDenseRetriever(docs, encoder=lambda values: dense_encoder(values))
    assert one.metadata == two.metadata
    assert one.cache_identity != two.cache_identity
    first_store = CandidateStore(tmp_path, {"Dense": one}, cutoff=10)
    second_store = CandidateStore(tmp_path, {"Dense": two}, cutoff=10)
    first = first_store.get("Dense", "task", "python")
    second = second_store.get("Dense", "task", "python")
    assert first_store._path("Dense", "task", "python") != second_store._path("Dense", "task", "python")
    assert first.ids == second.ids and first.scores == second.scores and first.hash == second.hash


def test_opaque_injected_encoder_cache_is_not_shared_between_objects():
    docs = [SkillDocument("a", "Python", "python")]
    one = LocalDenseRetriever(docs, encoder=OpaqueDenseEncoder())
    two = LocalDenseRetriever(docs, encoder=OpaqueDenseEncoder())
    assert one.metadata == two.metadata
    assert one.cache_identity != two.cache_identity


def test_hybrid_identity_retains_corpus_and_child_bindings():
    docs = [SkillDocument("a", "Python", "python"), SkillDocument("b", "JavaScript", "javascript")]
    hybrid = HybridRRF(FrozenBM25(docs), LocalDenseRetriever(
        docs, encoder=dense_encoder, encoder_identity="fixture-v1"), depth=2, config_hash="config")
    assert hybrid.cache_identity["corpus_hash"] == hybrid.metadata["corpus_hash"]
    assert hybrid.cache_identity["bm25"]["corpus_hash"]
    assert hybrid.cache_identity["dense"]["corpus_hash"]


def test_multiprocess_simultaneous_candidate_creation_is_single_write(tmp_path):
    context = mp.get_context("fork")
    barrier = context.Barrier(3); output = context.Queue(); counter = context.Value("i", 0)
    args = (str(tmp_path), barrier, counter, output, "alpha")
    first = context.Process(target=_candidate_worker, args=args)
    second = context.Process(target=_candidate_worker, args=args)
    first.start(); second.start(); barrier.wait(timeout=10)
    rows = [output.get(timeout=15), output.get(timeout=15)]
    first.join(15); second.join(15)
    assert first.exitcode == second.exitcode == 0
    assert [row[0] for row in rows] == ["ok", "ok"] and rows[0][1:] == rows[1][1:]
    assert counter.value == 1
    assert len(list(tmp_path.glob("*.json"))) == 1 and len(list(tmp_path.glob("*.lock"))) == 1


def test_multiprocess_existing_candidate_reads_do_not_rerank(tmp_path):
    CandidateStore(tmp_path, {"BM25": QueryRetriever()}, cutoff=10).get("BM25", "task", "alpha")
    context = mp.get_context("fork")
    barrier = context.Barrier(3); output = context.Queue(); counter = context.Value("i", 0)
    args = (str(tmp_path), barrier, counter, output, "alpha")
    first = context.Process(target=_candidate_worker, args=args)
    second = context.Process(target=_candidate_worker, args=args)
    first.start(); second.start(); barrier.wait(timeout=10)
    rows = [output.get(timeout=15), output.get(timeout=15)]
    first.join(15); second.join(15)
    assert first.exitcode == second.exitcode == 0 and all(row[0] == "ok" for row in rows)
    assert counter.value == 0


def test_multiprocess_dense_cache_reuse_requires_declared_encoder_identity(tmp_path):
    context = mp.get_context("fork")
    barrier = context.Barrier(3); output = context.Queue()
    first = context.Process(target=_dense_worker, args=(str(tmp_path), barrier, output))
    second = context.Process(target=_dense_worker, args=(str(tmp_path), barrier, output))
    first.start(); second.start(); barrier.wait(timeout=10)
    rows = [output.get(timeout=15), output.get(timeout=15)]
    first.join(15); second.join(15)
    assert first.exitcode == second.exitcode == 0
    assert rows[0][0] == rows[1][0] == "ok" and rows[0][1:] == rows[1][1:]
    assert len(list(tmp_path.glob("*.json"))) == 1 and len(list(tmp_path.glob("*.lock"))) == 1


def test_undeclared_injected_encoder_identity_is_process_scoped():
    context = mp.get_context("fork"); output = context.Queue()
    first = context.Process(target=_undeclared_dense_identity_worker, args=(output,))
    second = context.Process(target=_undeclared_dense_identity_worker, args=(output,))
    first.start(); second.start()
    identities = [output.get(timeout=15), output.get(timeout=15)]
    first.join(15); second.join(15)
    assert first.exitcode == second.exitcode == 0
    assert identities[0] != identities[1]


def test_candidate_lock_inode_survives_failure_and_recovery(tmp_path):
    failing = CandidateStore(tmp_path, {"BM25": QueryRetriever(fail=True)}, cutoff=10)
    with pytest.raises(RuntimeError, match="injected"):
        failing.get("BM25", "task", "alpha")
    lock = Path(str(failing._path("BM25", "task", "alpha")) + ".lock")
    inode = lock.stat().st_ino
    recovered = CandidateStore(tmp_path, {"BM25": QueryRetriever()}, cutoff=10)
    assert recovered.get("BM25", "task", "alpha").ids[0] == "a"
    assert lock.stat().st_ino == inode


def test_response_journal_multiprocess_same_answer_and_stable_lock(tmp_path):
    context = mp.get_context("fork")
    barrier = context.Barrier(3); output = context.Queue()
    first = context.Process(target=_journal_worker, args=(str(tmp_path), barrier, output, {"selected": "a"}))
    second = context.Process(target=_journal_worker, args=(str(tmp_path), barrier, output, {"selected": "a"}))
    first.start(); second.start(); barrier.wait(timeout=10)
    rows = [output.get(timeout=15), output.get(timeout=15)]
    first.join(15); second.join(15)
    assert first.exitcode == second.exitcode == 0 and all(row[0] == "ok" for row in rows)
    journal = ResponseJournal(tmp_path, {"run": "concurrency"})
    assert journal.get("ab" * 32) == {"selected": "a"}
    assert Path(str(journal._path("ab" * 32)) + ".lock").is_file()


def test_response_journal_multiprocess_conflicting_answer_fails_closed(tmp_path):
    context = mp.get_context("fork")
    barrier = context.Barrier(3); output = context.Queue()
    first = context.Process(target=_journal_worker, args=(str(tmp_path), barrier, output, {"selected": "a"}))
    second = context.Process(target=_journal_worker, args=(str(tmp_path), barrier, output, {"selected": "b"}))
    first.start(); second.start(); barrier.wait(timeout=10)
    rows = [output.get(timeout=15), output.get(timeout=15)]
    first.join(15); second.join(15)
    assert first.exitcode == second.exitcode == 0
    assert sorted(row[0] for row in rows) == ["error", "ok"]
    assert "JOURNAL_ANSWER_CONFLICT" in next(row[2] for row in rows if row[0] == "error")


def test_resume_store_multiprocess_same_result_is_idempotent(tmp_path):
    context = mp.get_context("fork")
    barrier = context.Barrier(3); output = context.Queue()
    first = context.Process(target=_resume_worker, args=(str(tmp_path), barrier, output, {"selected": "a"}))
    second = context.Process(target=_resume_worker, args=(str(tmp_path), barrier, output, {"selected": "a"}))
    first.start(); second.start(); barrier.wait(timeout=10)
    rows = [output.get(timeout=15), output.get(timeout=15)]
    first.join(15); second.join(15)
    assert first.exitcode == second.exitcode == 0 and all(row[0] == "ok" for row in rows)
    assert ResumeStore(tmp_path, {"run": "concurrency"}).get("task", "B2") == {"selected": "a"}
