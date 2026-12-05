"""Decision-time routing features (available BEFORE any Jev call).

Sources: the frozen Hybrid candidate record (scores, BM25/Dense source ranks), the query text, and the free local
capability check of the H0 top-1 skill (H2 remediation modules).  None of these uses Gold, a model answer or an
evaluator output.  In R7 only ``ids``/``scores`` were logged online; every feature here is RE-DERIVED offline from
pre-decision inputs, so they are labelled OFFLINE_FROM_PRE_DECISION_INPUTS, never "online R7 features".
"""
from __future__ import annotations

import math
from typing import Mapping

from ..h2.acceptance_policy import local_assessment
from ..h2.requirement_extractor import extract_requirements, hard_requirements
from ..retrieval.bm25 import terms

DEPTH_SENTINEL = 101            # a source that did not return the candidate within depth 100
FEATURES = (
    ("top1_hybrid_score", "RRF score of the Hybrid top-1", "RRF score"),
    ("top1_top2_margin", "RRF score difference top-1 minus top-2", "RRF score"),
    ("score_entropy", "Shannon entropy of the 20 RRF scores normalised to sum 1", "nats"),
    ("bm25_dense_agree_top1", "1 if BM25 and Dense both rank the Hybrid top-1 first", "binary"),
    ("top1_best_source_rank", "min(BM25 rank, Dense rank) of the Hybrid top-1", "rank"),
    ("top1_worst_source_rank", "max(BM25 rank, Dense rank) of the Hybrid top-1 (101 = absent)", "rank"),
    ("query_terms", "distinct frozen-tokenizer query terms", "count"),
    ("hard_requirements", "HARD requirements from REQUIREMENT_EXTRACTOR_V1", "count"),
    ("h0_hard_supported_share", "share of HARD requirements SUPPORTED by H0 (1 if none)", "fraction"),
    ("h0_hard_contradicted", "HARD requirements CONTRADICTED by H0", "count"),
)
FEATURE_NAMES = tuple(name for name, _, _ in FEATURES)
AVAILABILITY = "OFFLINE_FROM_PRE_DECISION_INPUTS"
FORBIDDEN_INPUT_KEYS = ("gold", "label", "correct", "skill_ids", "answer", "selected_choice", "outcome")


def _no_outcomes(mapping: Mapping, where: str) -> None:
    bad = [k for k in mapping if any(word in str(k).casefold() for word in FORBIDDEN_INPUT_KEYS)]
    if bad:
        raise ValueError(f"VOC_FEATURE_INPUT_CONTAINS_OUTCOME_FIELD:{where}:{bad}")


def rag_features(record: Mapping) -> dict:
    _no_outcomes(record, "candidate_record")
    prov = record["provenance"]
    scores = [float(p["hybrid_score"]) for p in prov]
    total = sum(scores)
    probs = [s / total for s in scores] if total > 0 else [1.0 / len(scores)] * len(scores)
    ranks = prov[0].get("source_ranks", {})
    bm25, dense = ranks.get("BM25", DEPTH_SENTINEL), ranks.get("Dense", DEPTH_SENTINEL)
    return {"top1_hybrid_score": scores[0],
            "top1_top2_margin": scores[0] - scores[1] if len(scores) > 1 else scores[0],
            "score_entropy": -sum(p * math.log(p) for p in probs if p > 0),
            "bm25_dense_agree_top1": int(bm25 == 1 and dense == 1),
            "top1_best_source_rank": min(bm25, dense), "top1_worst_source_rank": max(bm25, dense)}


def task_features(record: Mapping, query: str, h0_metadata: Mapping, h0_body: str) -> dict:
    requirements = extract_requirements(query)
    hard = hard_requirements(requirements)
    h0 = local_assessment(requirements, record["provenance"][0]["skill_id"], h0_metadata, h0_body)
    features = {**rag_features(record), "query_terms": len(set(terms(query))), "hard_requirements": len(hard),
                "h0_hard_supported_share": (len(h0["supported"]) / len(hard)) if hard else 1.0,
                "h0_hard_contradicted": len(h0["contradicted"])}
    if tuple(features) != FEATURE_NAMES:
        raise AssertionError("feature order drift")
    return features
