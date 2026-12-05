"""Frozen reciprocal-rank fusion; no candidate expansion."""
from __future__ import annotations

from ..common import digest, implementation_identity


def rrf_fuse(rankings: dict[str, list[str]], *, k: int, depth: int = 100,
             rrf_constant: int = 60) -> tuple[list[str], dict[str, float], list[dict]]:
    if min(k, depth, rrf_constant) < 1:
        raise ValueError("positive fusion parameters required")
    scores: dict[str, float] = {}
    evidence: dict[str, dict] = {}
    for source, ids in rankings.items():
        for rank, sid in enumerate(ids[:depth], 1):
            scores[sid] = scores.get(sid, 0.0) + 1.0 / (rrf_constant + rank)
            row = evidence.setdefault(sid, {"sources": [], "source_ranks": {}})
            row["sources"].append(source)
            row["source_ranks"][source] = rank
    ids = sorted(scores, key=lambda sid: (-scores[sid], sid))[:k]
    lineage = [{"skill_id": sid, "rank": rank, "hybrid_score": scores[sid], **evidence[sid]}
               for rank, sid in enumerate(ids, 1)]
    return ids, {sid: scores[sid] for sid in ids}, lineage


class HybridRRF:
    def __init__(self, bm25, dense, *, depth: int = 100, rrf_constant: int = 60,
                 config_hash: str = "UNBOUND_ENGINEERING_CONFIG"):
        if min(depth, rrf_constant) < 1:
            raise ValueError("positive frozen fusion parameters required")
        bm25_ids = tuple(getattr(bm25, "ids", ()))
        dense_ids = tuple(getattr(dense, "ids", ()))
        if (len(bm25_ids) != len(set(bm25_ids)) or len(dense_ids) != len(set(dense_ids))
                or set(bm25_ids) != set(dense_ids)):
            raise ValueError("BM25 and Dense must contain the same skill ID set")
        self.bm25, self.dense = bm25, dense
        self.depth, self.rrf_constant = depth, rrf_constant
        documents = getattr(bm25, "documents", {})
        corpus = [(sid, documents[sid].name, documents[sid].description) for sid in sorted(documents)]
        self.metadata = {"rule": "reciprocal_rank_fusion", "depth": depth,
                         "rrf_constant": rrf_constant, "bm25": bm25.metadata,
                         "dense": dense.metadata, "corpus_hash": digest(corpus),
                         "candidate_config_hash": config_hash}
        self.cache_identity = {
            "schema": "jev-bah-hybrid-cache-identity-1",
            "metadata": self.metadata,
            "corpus_hash": self.metadata["corpus_hash"],
            "candidate_config_hash": config_hash,
            "bm25": getattr(bm25, "cache_identity", bm25.metadata),
            "dense": getattr(dense, "cache_identity", dense.metadata),
            "implementation": implementation_identity(
                __file__, runtime_objects=(rrf_fuse, type(self))),
        }

    def rank_with_provenance(self, query: str, k: int):
        b_ids, _ = self.bm25.rank(query, self.depth)
        d_ids, _ = self.dense.rank(query, self.depth)
        return rrf_fuse({"BM25": b_ids, "Dense": d_ids}, k=k, depth=self.depth,
                        rrf_constant=self.rrf_constant)

    def rank(self, query: str, k: int):
        ids, scores, _ = self.rank_with_provenance(query, k)
        return ids, scores

