"""Local-only normalized dense retrieval with a verified model manifest."""
from __future__ import annotations

import json
import os
import secrets
import threading
import weakref
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from ..common import callable_identity, checksum, digest, implementation_identity
from .bm25 import SkillDocument

_INJECTED_ENCODER_PROCESS_SCOPES: dict[int, str] = {}
# id() is reused after an object is freed, so it cannot name an encoder.  A nonce held in a weak mapping lives
# exactly as long as the encoder object it names (CLAUDE-V9-BUG-05).
_INJECTED_ENCODER_OBJECT_NONCES: dict[int, tuple[weakref.ReferenceType, str]] = {}
_INJECTED_ENCODER_NONCE_LOCK = threading.Lock()


def _injected_encoder_object_nonce(encoder: object) -> str:
    """Name the exact live object without invoking user-defined equality or hashing.

    WeakKeyDictionary follows referent ``__eq__``/``__hash__`` semantics, so two distinct
    but equal encoders can alias.  The id-keyed entry below is safe against id reuse because
    the weak reference must still resolve to the identical object and its callback removes
    the entry when that object dies.
    """
    try:
        object_id = id(encoder)
        with _INJECTED_ENCODER_NONCE_LOCK:
            prior = _INJECTED_ENCODER_OBJECT_NONCES.get(object_id)
            if prior is not None and prior[0]() is encoder:
                return prior[1]

            def discard(reference, *, expected_id=object_id):
                with _INJECTED_ENCODER_NONCE_LOCK:
                    current = _INJECTED_ENCODER_OBJECT_NONCES.get(expected_id)
                    if current is not None and current[0] is reference:
                        _INJECTED_ENCODER_OBJECT_NONCES.pop(expected_id, None)

            nonce = secrets.token_hex(16)
            reference = weakref.ref(encoder, discard)
            _INJECTED_ENCODER_OBJECT_NONCES[object_id] = (reference, nonce)
            return nonce
    except TypeError:                       # not weak-referenceable: never share
        return "instance:" + secrets.token_hex(16)


def _injected_encoder_process_scope() -> str:
    pid = os.getpid()
    # A PID-keyed lazy nonce is renewed after fork; a module-level constant would be inherited.
    return _INJECTED_ENCODER_PROCESS_SCOPES.setdefault(pid, f"{pid}:{secrets.token_hex(16)}")


class LocalDenseRetriever:
    def __init__(
        self,
        documents: Iterable[SkillDocument],
        model_path: str | Path | None = None,
        model_manifest: str | Path | None = None,
        *,
        encoder: Callable[[list[str]], np.ndarray] | object | None = None,
        batch_size: int = 32,
        encoder_identity: str | dict | None = None,
    ):
        self.documents = {d.skill_id: d for d in documents}
        self.ids = sorted(self.documents)
        if not self.ids or batch_size < 1:
            raise ValueError("nonempty documents and positive batch size required")
        self.batch_size = batch_size
        self._injected_encoder = encoder is not None
        if encoder is None:
            if model_path is None or model_manifest is None:
                raise ValueError("verified local model required")
            base = Path(model_path).resolve()
            manifest = json.loads(Path(model_manifest).read_text())
            for name, expected in manifest["files"].items():
                candidate = (base / name).resolve()
                if base != candidate and base not in candidate.parents:
                    raise ValueError("model manifest path traversal")
                if not candidate.is_file() or checksum(candidate) != expected:
                    raise ValueError("dense checkpoint missing or hash mismatch")
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(str(base), device="cpu", local_files_only=True)
            self.encoder.max_seq_length = 256
            model_meta = {"model": manifest["model"], "revision": manifest["revision"],
                          "checkpoint_hash": digest(manifest)}
            from importlib.metadata import version
            encoder_cache_identity = {"scope": "verified-checkpoint", **model_meta,
                                      "libraries": {name: version(name) for name in
                                                    ("sentence-transformers", "transformers", "torch")}}
        else:
            self.encoder = encoder
            model_meta = {"model": "INJECTED_ENGINEERING_ENCODER", "revision": "test-only"}
            if encoder_identity is None:
                encoder_cache_identity = {
                    "scope": "process-local-unverified-injected-encoder",
                    "process_nonce": _injected_encoder_process_scope(),
                    "object_nonce": _injected_encoder_object_nonce(encoder),
                    "loaded_callable": callable_identity(encoder),
                }
            else:
                digest(encoder_identity)
                encoder_cache_identity = {"scope": "caller-declared-injected-encoder",
                                          "identity": encoder_identity,
                                          "loaded_callable": callable_identity(encoder)}
        texts = [self.documents[sid].name + "\n" + self.documents[sid].description for sid in self.ids]
        self.vectors = self.encode(texts)
        self.metadata = {**model_meta, "fields": ["name", "description"], "normalize_embeddings": True,
                         "chunk_pooling": "mean normalized 254-token chunks",
                         "encoded_skills": len(self.ids), "encoded_chunks": self.chunk_count,
                         "batch_size": self.batch_size}
        self.corpus_hash = digest({"schema": "jev-bah-dense-encoding-corpus-1",
                                   "documents": [(sid, self.documents[sid].name,
                                                  self.documents[sid].description) for sid in self.ids]})
        self.cache_identity = {
            "schema": "jev-bah-dense-cache-identity-1",
            "metadata": self.metadata,
            "corpus_hash": self.corpus_hash,
            "encoder_identity": encoder_cache_identity,
            "preprocessing": {"fields": ["name", "description"], "max_seq_length": 256,
                              "chunk_size_tokens": 254, "chunk_pooling": "mean-then-renormalize",
                              "normalize_embeddings": True, "batch_size": self.batch_size},
            "implementation": implementation_identity(
                __file__, runtime_objects=(type(self), _injected_encoder_object_nonce),
                numpy_version=np.__version__),
        }

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts or any(not isinstance(text, str) for text in texts):
            raise ValueError("nonempty string batch required")
        if hasattr(self.encoder, "tokenizer"):
            tokenizer = self.encoder.tokenizer
            chunks: list[str] = []
            spans: list[tuple[int, int]] = []
            for value in texts:
                token_ids = tokenizer.encode(value, add_special_tokens=False, truncation=False, verbose=False)
                begin = len(chunks)
                chunks.extend(tokenizer.decode(token_ids[offset:offset + 254], skip_special_tokens=True)
                              for offset in range(0, len(token_ids), 254))
                if begin == len(chunks):
                    chunks.append("")
                spans.append((begin, len(chunks)))
        else:
            chunks, spans = list(texts), [(i, i + 1) for i in range(len(texts))]
        self.chunk_count = len(chunks)
        if callable(self.encoder) and not hasattr(self.encoder, "encode"):
            values = self.encoder(chunks)
        else:
            batches = []
            for begin in range(0, len(chunks), self.batch_size):
                batches.append(np.asarray(self.encoder.encode(
                    chunks[begin:begin + self.batch_size], batch_size=self.batch_size,
                    normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
            values = np.concatenate(batches, axis=0)
        encoded = np.asarray(values, dtype=np.float32)
        if encoded.ndim != 2 or encoded.shape[0] != len(chunks) or not np.all(np.isfinite(encoded)):
            raise ValueError("encoder returned invalid matrix")
        if self._injected_encoder:
            encoded = encoded / np.maximum(np.linalg.norm(encoded, axis=1, keepdims=True), 1e-12)
        matrix = np.stack([encoded[begin:end].mean(axis=0) for begin, end in spans])
        return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)

    def rank(self, query: str, k: int) -> tuple[list[str], dict[str, float]]:
        if type(k) is not int or not 1 <= k <= len(self.ids):
            raise ValueError("k must lie in 1..library size")
        scores = self.vectors @ self.encode([query])[0]
        if k == len(self.ids):
            candidates = np.arange(len(self.ids))
        else:
            threshold = float(np.partition(scores, len(scores) - k)[len(scores) - k])
            above = np.flatnonzero(scores > threshold)
            tied = sorted(np.flatnonzero(scores == threshold), key=lambda i: self.ids[i])
            candidates = np.asarray([*above, *tied[:k - len(above)]], dtype=int)
        order = sorted(candidates, key=lambda i: (-float(scores[i]), self.ids[i]))
        ids = [self.ids[i] for i in order]
        return ids, {self.ids[i]: float(scores[i]) for i in order}

