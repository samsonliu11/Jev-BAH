from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class GateFeatures:
    query_tokens: int
    query_constraints: int
    bm25_dense_overlap: float
    top_score_margin: float
    dual_source_fraction: float
    candidate_count: int

    def as_dict(self):
        return asdict(self)


def extract_gate_features(query: str, candidate_ids: list[str], scores: list[float],
                          provenance: list[dict]) -> GateFeatures:
    if not isinstance(query, str) or not query.strip() or len(candidate_ids) != len(scores):
        raise ValueError("aligned query, candidates, and scores required")
    if len(candidate_ids) != len(set(candidate_ids)) or not candidate_ids:
        raise ValueError("nonempty unique candidates required")
    if len(provenance) != len(candidate_ids):
        raise ValueError("complete candidate provenance required")
    by_id = {row.get("skill_id"): row for row in provenance if isinstance(row, dict)}
    if set(by_id) != set(candidate_ids) or any(not row.get("sources") for row in provenance):
        raise ValueError("complete BM25/Dense provenance required")
    if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores):
        raise ValueError("finite candidate scores required")
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    conjunctions = sum(t in {"and", "with", "plus", "without", "must"} for t in tokens)
    dual = sum(len(row.get("sources", ())) == 2 for row in provenance) / max(1, len(provenance))
    source_sets = {source: {row["skill_id"] for row in provenance if source in row.get("sources", ())}
                   for source in ("BM25", "Dense")}
    union = source_sets["BM25"] | source_sets["Dense"]
    overlap = len(source_sets["BM25"] & source_sets["Dense"]) / max(1, len(union))
    margin = scores[0] - scores[1] if len(scores) > 1 else (scores[0] if scores else 0.0)
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (overlap, dual)) or not math.isfinite(margin):
        raise ValueError("nonfinite gate features")
    return GateFeatures(len(tokens), conjunctions, overlap, margin, dual, len(candidate_ids))

