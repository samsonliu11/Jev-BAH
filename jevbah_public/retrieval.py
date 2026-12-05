"""Progress reporting and a verified corpus-vector cache around the frozen retrieval build."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from pathlib import Path

from . import RESEARCH_CORE, VERSION, ensure_core_on_path
from .paths import user_data_dir

ensure_core_on_path()

STAGES = ("Validating Dataset", "Loading Dataset", "Building BM25 Index", "Loading MiniLM", "Encoding Skills",
          "Building Dense Index", "Encoding Queries", "Computing Similarities", "RRF Fusion", "Preparing Candidates")
CACHE_SCHEMA = "jev-bah-public-dense-corpus-cache-1"
CHUNK_TOKENS = 254


def cache_dir() -> Path:
    return user_data_dir() / "index_cache"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Progress:
    """Real counts for each retrieval stage, throttled."""

    def __init__(self, emit, interval: float = 0.25):
        self.emit, self.interval = emit, interval
        self.last: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.state: dict[str, str] = {}
        self.done: dict[str, tuple] = {}

    def send(self, stage: str, state: str, done=None, total=None, unit=None, force=False, **extra):
        now = time.monotonic()
        if state == "running" and done is not None and not force and done != total:
            if now - self.last.get(stage, float("-inf")) < self.interval:
                return
        self.last[stage] = now
        self.state[stage] = state
        if done is not None:
            self.done[stage] = (done, total, unit)
        self.emit({"event": "retrieval_progress", "phase": "retrieval", "stage": stage, "state": state, "done": done,
                   "total": total, "unit": unit, **extra})

    def bump(self, stage: str, total: int, unit: str) -> None:
        n = self.counts[stage] = self.counts.get(stage, 0) + 1
        self.send(stage, "running", n, total, unit)


def cache_key(protocol: dict, model_dir: Path, texts: list[str], batch_size: int) -> dict:
    """Everything the corpus vectors depend on."""
    from importlib.metadata import version
    import numpy as np
    import torch
    from .datasets import SKILLRET_COMMIT
    split = protocol["data_split"]
    src = RESEARCH_CORE / "src/jev_bah"
    return {
        "schema": CACHE_SCHEMA, "skillret_revision": SKILLRET_COMMIT, "split": split,
        "dataset_sha256": protocol["input_hashes"]["skills_" + split], "corpus_text_sha256": _digest(texts),
        "skill_count": len(texts), "model_manifest_sha256": _sha(model_dir / "manifest.json"),
        "model_config": {"device": "cpu", "max_seq_length": 256, "normalize_embeddings": True, "batch_size": batch_size},
        "preprocessing": {"fields": ["name", "description"], "join": "\\n", "chunk_tokens": CHUNK_TOKENS,
                          "pooling": "mean-then-renormalize"},
        "implementation": {name: _sha(src / name) for name in ("retrieval/dense.py", "retrieval/bm25.py",
                                                               "retrieval/hybrid.py", "calibrated/rag.py")},
        "public_edition": VERSION,
        "libraries": {n: version(n) for n in ("sentence-transformers", "transformers", "torch")} | {"numpy": np.__version__},
        "runtime": {"machine": platform.machine(), "system": platform.system(), "torch_threads": torch.get_num_threads()},
    }


class CorpusCache:
    """Corpus vectors as .npy (no pickle) with a hash-checked sidecar; atomic writes under a file lock."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else cache_dir()

    def paths(self, key: dict) -> tuple[Path, Path, Path]:
        name = _digest(key)
        return self.root / f"{name}.npy", self.root / f"{name}.json", self.root / f"{name}.lock"

    def status(self, key: dict) -> str:
        npy, meta, _ = self.paths(key)
        return "Cached" if npy.is_file() and meta.is_file() else "Not built"

    def load(self, key: dict):
        """Verified vectors and chunk count, or None."""
        import numpy as np
        npy, meta_path, _ = self.paths(key)
        if not (npy.is_file() and meta_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("key") != key or meta.get("sha256") != _sha(npy):
                return None
            vectors = np.load(npy, allow_pickle=False)
            if (vectors.dtype != np.float32 or vectors.ndim != 2 or list(vectors.shape) != meta["shape"]
                    or vectors.shape[0] != key["skill_count"] or not np.all(np.isfinite(vectors))
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)):
                return None
            return vectors, int(meta["chunk_count"])
        except Exception:
            return None

    def save(self, key: dict, vectors, chunk_count: int) -> None:
        import numpy as np
        npy, meta_path, _ = self.paths(key)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp_npy = tmp_meta = None
        try:
            fd, tmp_npy = tempfile.mkstemp(dir=self.root, prefix=".partial-", suffix=".npy")
            with os.fdopen(fd, "wb") as f:
                np.save(f, np.ascontiguousarray(vectors, dtype=np.float32), allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            meta = {"key": key, "sha256": _sha(Path(tmp_npy)), "shape": list(vectors.shape), "chunk_count": int(chunk_count),
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            fd, tmp_meta = tempfile.mkstemp(dir=self.root, prefix=".partial-", suffix=".json")
            with os.fdopen(fd, "w") as f:
                json.dump(meta, f, sort_keys=True)
            os.replace(tmp_npy, npy)
            os.replace(tmp_meta, meta_path)   #sidecar last: an entry exists only when both are complete
            tmp_npy = tmp_meta = None
        finally:
            for t in (tmp_npy, tmp_meta):
                if t and os.path.exists(t):
                    os.unlink(t)

    def entries(self) -> list[dict]:
        out = []
        for meta in sorted(self.root.glob("*.json")) if self.root.is_dir() else []:
            try:
                m = json.loads(meta.read_text())
                out.append({"split": m["key"]["split"], "skills": m["shape"][0], "created_utc": m.get("created_utc"),
                            "bytes": meta.with_suffix(".npy").stat().st_size})
            except Exception:
                continue
        return out

    def clear(self) -> int:
        """Remove cache files written by this program."""
        if not self.root.is_dir():
            return 0
        n = 0
        for p in self.root.iterdir():
            if p.is_file() and (p.suffix in (".npy", ".json", ".lock") or p.name.startswith(".partial-")):
                p.unlink()
                n += 1
        return n


def _swap(cls, name, wrapper):
    """Install a wrapper on a class; returns a restore function that puts the original back exactly."""
    had = name in vars(cls)
    orig = vars(cls).get(name)

    def restore():
        if had:
            setattr(cls, name, orig)
        elif name in vars(cls):
            delattr(cls, name)

    setattr(cls, name, wrapper)
    return restore


def build(protocol: dict, skillret: Path, model_dir: Path, output: Path, emit, *, use_cache: bool = True,
          cache: CorpusCache | None = None) -> dict:
    """Run the frozen candidate build with stage progress and the corpus cache; outputs are unchanged."""
    from jev_bah.calibrated import rag
    from jev_bah.retrieval.bm25 import FrozenBM25
    from jev_bah.retrieval.dense import LocalDenseRetriever
    from jev_bah.retrieval.candidate_store import CandidateStore
    from filelock import FileLock

    cache = cache or CorpusCache()
    prog = Progress(emit)
    n_skills, n_tasks = int(protocol["skill_count"]), int(protocol["task_count"])
    restores = {}
    info = {"cache": "Disabled" if not use_cache else None}

    def frozen_emit(e):
        phase, state = e.get("phase"), e.get("state")
        if phase == "load_skills" and state == "start":
            prog.send("Validating Dataset", "complete", force=True)
            prog.send("Loading Dataset", "running", None, n_skills, "skills")
        elif phase == "load_skills" and state == "complete":
            prog.send("Loading Dataset", "complete", n_skills, n_skills, "skills")
        elif phase == "index" and state == "start":
            prog.send("Building BM25 Index", "running", None, n_skills, "skills")
        elif phase == "retrieval" and state == "running":
            prog.send("Preparing Candidates", "running", e.get("completed"), e.get("total"), "tasks")
        emit(e)

    def bm25_init(self, *a, **k):
        restores.pop("bm25")()   #restore before the frozen identity is computed
        FrozenBM25.__init__(self, *a, **k)
        prog.send("Building BM25 Index", "complete", len(self.ids), n_skills, "skills")
        prog.send("Loading MiniLM", "running", force=True)

    def corpus_encode(self, texts):
        restores.pop("dense")()
        prog.send("Loading MiniLM", "complete", force=True)
        key = cache_key(protocol, model_dir, texts, self.batch_size) if use_cache else None
        if use_cache:
            prog.send("Encoding Skills", "running", None, len(texts), "skills", cache="Checking")
            cache.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with FileLock(str(cache.paths(key)[2])):
                hit = cache.load(key)
                if hit is not None:
                    vectors, self.chunk_count = hit
                    info["cache"] = "Verified"
                    prog.send("Encoding Skills", "complete", len(texts), len(texts), "skills", cache="Verified",
                              chunks_done=self.chunk_count, chunks_total=self.chunk_count)
                    prog.send("Building Dense Index", "complete", len(texts), len(texts), "skills", cache="Verified")
                    _hook_queries(self)
                    return vectors
                info["cache"] = "Building"
                vectors = _encode_with_progress(self, texts)
                cache.save(key, vectors, self.chunk_count)
        else:
            vectors = _encode_with_progress(self, texts)
        prog.send("Building Dense Index", "complete", len(texts), len(texts), "skills", cache=info["cache"])
        _hook_queries(self)
        return vectors

    def _encode_with_progress(self, texts):
        tok = self.encoder.tokenizer
        tok_encode, st_encode = tok.encode, self.encoder.encode
        ends: list[int] = []
        state = {"chunks": 0}

        def counting_tokenize(value, *a, **k):
            ids = tok_encode(value, *a, **k)
            ends.append((ends[-1] if ends else 0) + max(1, math.ceil(len(ids) / CHUNK_TOKENS)))
            prog.send("Encoding Skills", "running", 0, len(texts), "skills", stage_detail="tokenizing",
                      tokenized=len(ends), cache=info["cache"])
            return ids

        def counting_encode(batch, *a, **k):
            out = st_encode(batch, *a, **k)
            state["chunks"] += len(batch)
            total = ends[-1] if ends else None
            done = bisect.bisect_right(ends, state["chunks"])
            prog.send("Encoding Skills", "running", done, len(texts), "skills", chunks_done=state["chunks"],
                      chunks_total=total, cache=info["cache"])
            if total is not None and state["chunks"] >= total:
                prog.send("Building Dense Index", "running", None, len(texts), "skills", force=True)
            return out

        tok.encode = counting_tokenize
        self.encoder.encode = counting_encode
        try:
            vectors = LocalDenseRetriever.encode(self, texts)
        finally:
            del tok.encode
            del self.encoder.encode
        prog.send("Encoding Skills", "complete", len(texts), len(texts), "skills", chunks_done=self.chunk_count,
                  chunks_total=self.chunk_count, cache=info["cache"])
        return vectors

    def _hook_queries(dense):
        #instance attributes only; frozen identities hash class methods
        enc, rank = dense.encode, dense.rank

        def q_encode(texts):
            prog.bump("Encoding Queries", n_tasks, "queries")
            return enc(texts)

        def q_rank(query, k):
            out = rank(query, k)
            prog.bump("Computing Similarities", n_tasks, "queries")
            return out

        dense.encode, dense.rank = q_encode, q_rank

    def store_init(self, *a, **k):
        restores.pop("store")()
        CandidateStore.__init__(self, *a, **k)
        hybrid = self.retrievers.get("Hybrid")
        if hybrid is not None:
            fuse = hybrid.rank_with_provenance

            def fused(query, k):
                out = fuse(query, k)
                prog.bump("RRF Fusion", n_tasks, "tasks")
                return out

            hybrid.rank_with_provenance = fused

    prog.send("Validating Dataset", "running", force=True)
    restores.update(bm25=_swap(FrozenBM25, "__init__", bm25_init), dense=_swap(LocalDenseRetriever, "encode", corpus_encode),
                    store=_swap(CandidateStore, "__init__", store_init))
    try:
        body = rag.build(RESEARCH_CORE, protocol, skillret, model_dir, output, frozen_emit)
    finally:
        for name in list(restores):
            restores.pop(name)()
    for stage in STAGES:
        if prog.state.get(stage) != "complete":
            done, total, unit = prog.done.get(stage, (None, None, None))
            prog.send(stage, "complete", done, total, unit, force=True)
    body_cache = info["cache"] or "Building"
    emit({"event": "retrieval_progress", "phase": "retrieval", "stage": "Index", "state": "complete", "cache": body_cache})
    return body
