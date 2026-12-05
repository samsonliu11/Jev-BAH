import numpy as np
import pytest

from jev_bah.retrieval.bm25 import FrozenBM25, SkillDocument
from jev_bah.retrieval.dense import LocalDenseRetriever
from jev_bah.retrieval.hybrid import HybridRRF, rrf_fuse


DOCS = [
    SkillDocument("a", "Python PostgreSQL", "async database queries"),
    SkillDocument("b", "React UI", "browser components"),
    SkillDocument("c", "Python CSV", "parse tabular files"),
]


def encoder(texts):
    return np.asarray([[text.lower().count("python"), text.lower().count("react") + 0.1,
                        text.lower().count("csv") + 0.1] for text in texts], dtype=np.float32)


def test_bm25_frozen_parameters_and_ranking():
    bm25 = FrozenBM25(DOCS)
    assert bm25.metadata["k1"] == 1.2 and bm25.metadata["b"] == 0.75
    assert bm25.rank("python postgres", 3)[0][0] == "a"


def test_bm25_opaque_tie_break():
    ids, scores = FrozenBM25(DOCS).rank("unseen-token", 3)
    assert ids == ["a", "b", "c"] and not any(scores.values())


def test_bm25_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        FrozenBM25([DOCS[0], DOCS[0]])


def test_dense_normalizes_and_ranks():
    dense = LocalDenseRetriever(DOCS, encoder=encoder)
    assert np.allclose(np.linalg.norm(dense.vectors, axis=1), 1)
    assert dense.rank("react", 3)[0][0] == "b"


def test_dense_renormalizes_after_multi_chunk_mean_pooling():
    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(range(len(text.split())))

        def decode(self, ids, **kwargs):
            return f"{ids[0] if ids else 0}:{ids[-1] if ids else 0}"

    class ChunkEncoder:
        tokenizer = Tokenizer()

        def encode(self, texts, **kwargs):
            return np.asarray([[1.0, 0.0] if int(text.split(":", 1)[0]) == 0 else [0.0, 1.0]
                               for text in texts], dtype=np.float32)

    document = SkillDocument("long", "skill", "word " * 300)
    dense = LocalDenseRetriever([document], encoder=ChunkEncoder())
    assert dense.chunk_count == 2
    assert np.linalg.norm(dense.vectors[0]) == pytest.approx(1.0)


def test_rrf_formula_and_deduplication():
    ids, scores, lineage = rrf_fuse({"BM25": ["a", "b"], "Dense": ["b", "c"]}, k=3,
                                     depth=2, rrf_constant=60)
    assert ids[0] == "b" and len(ids) == len(set(ids)) == 3
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert lineage[0]["sources"] == ["BM25", "Dense"]


def test_hybrid_calls_each_component_and_is_fixed_set():
    hybrid = HybridRRF(FrozenBM25(DOCS), LocalDenseRetriever(DOCS, encoder=encoder), depth=3)
    ids, scores, lineage = hybrid.rank_with_provenance("python", 2)
    assert len(ids) == 2 and set(ids) <= {d.skill_id for d in DOCS}
    assert list(scores) == ids and [r["skill_id"] for r in lineage] == ids

