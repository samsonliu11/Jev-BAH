"""Frozen V6-compatible label-blind BM25 over name + description."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

from ..common import digest, implementation_identity

TOKEN = re.compile(r"[a-z][a-z0-9_-]{2,}", re.I)
STOP = {"the", "and", "for", "with", "this", "that", "from", "skill", "use", "you", "your", "when", "into"}


def terms(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("BM25 text must be a string")
    return [token for token in TOKEN.findall(text.lower()) if token not in STOP]


@dataclass(frozen=True)
class SkillDocument:
    skill_id: str
    name: str
    description: str
    body: str = ""


class FrozenBM25:
    """Exact BM25 with the frozen k1/b/fields and opaque-ID tie break."""

    def __init__(self, documents: Iterable[SkillDocument], *, k1: float = 1.2, b: float = 0.75):
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("invalid BM25 parameters")
        rows = list(documents)
        docs = {d.skill_id: d for d in rows}
        if not docs or len(docs) != len(rows):
            raise ValueError("nonempty unique documents required")
        self.documents: Mapping[str, SkillDocument] = docs
        self.ids = tuple(sorted(docs))
        self.n, self.k1, self.b = len(self.ids), k1, b
        self.metadata = {"algorithm": "ExactSparseAnchor-compatible", "k1": k1, "b": b,
                         "fields": ["name", "description[:500]"],
                         "tokenizer": "v6-index_builder.terms", "description_cap": 500}
        indexed_corpus = [(sid, docs[sid].name, docs[sid].description[:500]) for sid in self.ids]
        self.corpus_hash = digest({"schema": "jev-bah-bm25-index-corpus-1",
                                   "documents": indexed_corpus})
        self.cache_identity = {
            "schema": "jev-bah-bm25-cache-identity-1",
            "metadata": self.metadata,
            "corpus_hash": self.corpus_hash,
            "preprocessing": {"fields": ["name", "description[:500]"],
                              "tokenizer": "v6-index_builder.terms", "description_cap": 500},
            "implementation": implementation_identity(
                __file__, runtime_objects=(terms, type(self)), token_pattern=TOKEN.pattern,
                token_flags=TOKEN.flags, stop_words=sorted(STOP)),
        }
        postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.lengths: dict[str, int] = {}
        total = 0
        for sid in self.ids:
            frequencies = Counter(terms(docs[sid].name + "\n" + docs[sid].description[:500]))
            length = sum(frequencies.values())
            total += length
            self.lengths[sid] = length
            for token, frequency in frequencies.items():
                postings[token].append((sid, frequency))
        self.avgdl = total / max(1, self.n)
        self.postings = dict(postings)

    def rank(self, query: str, k: int) -> tuple[list[str], dict[str, float]]:
        if type(k) is not int or not 1 <= k <= self.n:
            raise ValueError("k must lie in 1..library size")
        scores: dict[str, float] = defaultdict(float)
        for token in sorted(set(terms(query))):
            matches = self.postings.get(token, ())
            if not matches:
                continue
            idf = math.log1p((self.n - len(matches) + 0.5) / (len(matches) + 0.5))
            for sid, frequency in matches:
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self.lengths[sid] / max(self.avgdl, 1e-12)
                )
                scores[sid] += idf * frequency * (self.k1 + 1) / denominator
        if len(scores) < k:
            for sid in self.ids:
                if sid not in scores:
                    scores[sid] = 0.0
                    if len(scores) >= k:
                        break
        ranked = sorted(scores, key=lambda sid: (-scores[sid], sid))[:k]
        return ranked, {sid: float(scores[sid]) for sid in ranked}

