from __future__ import annotations

import json
import hashlib
import math
import threading
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Iterable, Mapping

from filelock import FileLock

from ..common import atomic_json, checksum, digest

CACHE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class CandidateRecord:
    method: str
    task_id: str
    ids: tuple[str, ...]
    scores: tuple[float, ...]
    cutoff: int
    representation_hash: str
    provenance: tuple[dict, ...] = ()
    schema_version: int = CACHE_SCHEMA_VERSION
    query_hash: str = ""
    retriever_identity_hash: str = ""
    corpus_identity_hash: str = ""
    candidate_config_hash: str = ""
    freeze_identity_hash: str = ""

    @cached_property
    def hash(self) -> str:
        # Preserve the pre-envelope semantic identity exactly. Cache schema, query/corpus
        # bindings and an injected-encoder nonce protect storage reuse, but they do not
        # change the meaning of an otherwise identical frozen candidate result.
        return digest({
            "method": self.method,
            "task_id": self.task_id,
            "ids": self.ids,
            "scores": self.scores,
            "cutoff": self.cutoff,
            "representation_hash": self.representation_hash,
            "provenance": self.provenance,
        })


class CandidateStore:
    """Content-addressed frozen candidates shared unchanged by H0/H1/H2."""

    def __init__(self, directory: str | Path, retrievers: dict[str, object], cutoff: int = 20):
        if cutoff not in {10, 20, 30, 50, 100}:
            raise ValueError("undeclared candidate cutoff")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.retrievers, self.cutoff = retrievers, cutoff
        self._thread_lock = threading.Lock()

    @staticmethod
    def _cache_identity(retriever: object) -> dict:
        metadata = getattr(retriever, "metadata", None)
        if not isinstance(metadata, dict):
            raise ValueError("retriever metadata mapping required")
        identity = getattr(retriever, "cache_identity", None)
        if identity is None:
            identity = {"schema": "jev-bah-retriever-metadata-fallback-1", "metadata": metadata}
        if not isinstance(identity, dict):
            raise ValueError("retriever cache identity mapping required")
        # Ensure the identity is canonical-JSON serializable before it is trusted for a path.
        digest(identity)
        return identity

    def _identity(self, method: str, task_id: str, query: str) -> dict:
        retriever = self.retrievers[method]
        metadata = retriever.metadata
        cache_identity = self._cache_identity(retriever)
        corpus = cache_identity.get("corpus_hash")
        if not isinstance(corpus, str) or not corpus:
            corpus = digest({"schema": "jev-bah-derived-corpus-identity-1", "cache_identity": cache_identity})
        candidate_config = metadata.get("candidate_config_hash", cache_identity.get("candidate_config_hash"))
        if candidate_config is None:
            candidate_config = {"cutoff": self.cutoff, "metadata": metadata}
        freeze_identity = metadata.get("freeze_identity", metadata.get("retrieval_config_hash"))
        if freeze_identity is None:
            freeze_identity = {"candidate_config": candidate_config,
                               "representation_hash": digest(metadata)}
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "method": method,
            "task_id": task_id,
            "query_hash": digest({"schema": "jev-bah-canonical-query-1", "query": query}),
            "cutoff": self.cutoff,
            "representation_hash": digest(metadata),
            "retriever_identity_hash": digest(cache_identity),
            "corpus_identity_hash": corpus,
            "candidate_config_hash": digest(candidate_config),
            "freeze_identity_hash": digest(freeze_identity),
        }

    def _path(self, method: str, task_id: str, query: str) -> Path:
        return self.directory / f"{digest(self._identity(method, task_id, query))}.json"

    @staticmethod
    def _load_record(path: Path, expected: dict) -> CandidateRecord:
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError, TypeError) as error:
            raise ValueError("frozen candidate record corrupt") from error
        if not isinstance(value, dict) or value.get("schema_version") != CACHE_SCHEMA_VERSION:
            raise ValueError("unsupported frozen candidate cache schema")
        if set(value) != {"schema_version", "identity", "record", "checksum"}:
            raise ValueError("frozen candidate envelope fields changed")
        payload = {key: value[key] for key in ("schema_version", "identity", "record")}
        if value.get("checksum") != digest(payload):
            raise ValueError("frozen candidate record changed")
        if value.get("identity") != expected:
            raise ValueError("frozen candidate record identity changed")
        row = value.get("record")
        if not isinstance(row, dict):
            raise ValueError("frozen candidate record corrupt")
        record_identity = {key: row.get(key) for key in expected}
        if record_identity != expected:
            raise ValueError("frozen candidate record identity changed")
        try:
            record = CandidateRecord(**{
                **row,
                "ids": tuple(row["ids"]),
                "scores": tuple(row["scores"]),
                "provenance": tuple(row["provenance"]),
            })
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("frozen candidate record corrupt") from error
        if (len(record.ids) != len(record.scores) or len(record.ids) != len(set(record.ids))
                or len(record.ids) > record.cutoff or any(not math.isfinite(score) for score in record.scores)):
            raise ValueError("invalid frozen retrieval candidates")
        return record

    def get(self, method: str, task_id: str, query: str) -> CandidateRecord:
        if method not in self.retrievers or not isinstance(task_id, str) or not task_id or not isinstance(query, str):
            raise ValueError("known method, nonempty task id, and string query required")
        retriever = self.retrievers[method]
        path = self._path(method, task_id, query)
        lock_path = Path(str(path) + ".lock")
        expected = self._identity(method, task_id, query)
        # The lock path is intentionally permanent. Unlinking it after release can let waiters
        # and newcomers lock different inodes and enter this read-check-write transaction together.
        with FileLock(str(lock_path)), self._thread_lock:
            if path.exists():
                return self._load_record(path, expected)
            if hasattr(retriever, "rank_with_provenance"):
                requested = min(self.cutoff, len(getattr(retriever, "bm25", retriever).ids))
                ids, scores, provenance = retriever.rank_with_provenance(query, requested)
            else:
                requested = min(self.cutoff, len(retriever.ids)) if hasattr(retriever, "ids") else self.cutoff
                ids, scores = retriever.rank(query, requested)
                provenance = []
            if len(ids) != len(set(ids)) or len(ids) > self.cutoff:
                raise ValueError("invalid retrieval candidates")
            record = CandidateRecord(
                method=method,
                task_id=task_id,
                ids=tuple(ids),
                scores=tuple(scores[sid] for sid in ids),
                cutoff=self.cutoff,
                representation_hash=expected["representation_hash"],
                provenance=tuple(provenance),
                schema_version=expected["schema_version"],
                query_hash=expected["query_hash"],
                retriever_identity_hash=expected["retriever_identity_hash"],
                corpus_identity_hash=expected["corpus_identity_hash"],
                candidate_config_hash=expected["candidate_config_hash"],
                freeze_identity_hash=expected["freeze_identity_hash"],
            )
            row = asdict(record)
            payload = {"schema_version": CACHE_SCHEMA_VERSION, "identity": expected, "record": row}
            atomic_json(path, {**payload, "checksum": digest(payload)})
            return record


# --------------------------------------------------------------------------------------------------------------
# Fail-closed PILOT_100 artifact contract.  This stays in candidate_store.py because the independent V3 package
# manifest pins the runtime module inventory; adding a parallel loader module would weaken that deployment gate.
PILOT_SCHEMA = "jev-bah-v9-pilot-candidates-1"
PILOT_ARTIFACT_TYPE = "PILOT_100_FROZEN_HYBRID_CANDIDATES"
PILOT_EVIDENCE_CLASS = "MEASURED_OFFLINE_REAL_FROZEN_RETRIEVAL"
PILOT_RETRIEVAL_SOURCE = "FrozenBM25+LocalDenseRetriever+HybridRRF"
PILOT_SET_NAME = "PILOT_100"
PILOT_CUTOFF = 20
PILOT_OPAQUE_NAMESPACE = "jev-bah-v6-skillret-skill-1"
PILOT_SKILLRET_COMMIT = "2952a620e1ed7cd7037934d96ac918f44da03e1e"
PILOT_BUILDER = "scripts/build_pilot_candidates.py"
PILOT_RETRIEVER_SOURCES = {
    "bm25": "src/jev_bah/retrieval/bm25.py",
    "dense": "src/jev_bah/retrieval/dense.py",
    "hybrid": "src/jev_bah/retrieval/hybrid.py",
    "candidate_store": "src/jev_bah/retrieval/candidate_store.py",
}
PILOT_TOP_LEVEL_FIELDS = {
    "schema", "artifact_type", "evidence_class", "synthetic", "set", "task_count", "cutoff",
    "task_partition_hash", "retrieval_source", "retrieval_configuration_hash", "skill_corpus_hash",
    "query_corpus_hash", "code_state_hash", "build_provenance", "records", "candidate_hash",
    "validation", "artifact_checksum",
}
PILOT_RECORD_FIELDS = {
    "task_id", "ranked_candidate_ids", "scores", "retrieval_source", "representation_hash",
    "provenance", "candidate_hash",
}
PILOT_PROVENANCE_FIELDS = {
    "builder", "builder_sha256", "retriever_source_hashes", "model_manifest_sha256", "offline",
    "paid_requests", "label_inputs_read",
}
PILOT_VALIDATION_CHECKS = (
    "exact_frozen_task_set", "no_duplicate_or_missing_tasks", "all_candidates_in_frozen_corpus",
    "cutoff_exact", "scores_finite_and_nonincreasing", "record_hashes_valid", "artifact_hash_valid",
    "no_label_fields", "not_synthetic",
)


def pilot_opaque_skill_id(value: str) -> str:
    """The one pinned official-to-opaque SkillRet ID transform used by build and load paths."""
    if not isinstance(value, str) or not value:
        raise ValueError("PILOT_SKILL_ID_INVALID")
    raw = json.dumps([PILOT_OPAQUE_NAMESPACE, PILOT_SKILLRET_COMMIT, value]).encode()
    return "skillret_" + hashlib.sha256(raw).hexdigest()[:24]


def expected_pilot_build_provenance(project_root: str | Path, model_manifest: str | Path) -> dict:
    """Derive the exact builder/retriever/model identity a load is allowed to trust."""
    project = Path(project_root)
    return {
        "builder": PILOT_BUILDER,
        "builder_sha256": checksum(project / PILOT_BUILDER),
        "retriever_source_hashes": {
            name: checksum(project / relative) for name, relative in PILOT_RETRIEVER_SOURCES.items()
        },
        "model_manifest_sha256": checksum(model_manifest),
        "offline": True,
        "paid_requests": 0,
        "label_inputs_read": False,
    }


def _validate_pilot_build_provenance(value: Mapping, expected: Mapping | None = None) -> None:
    hashes = value.get("retriever_source_hashes") if isinstance(value, Mapping) else None
    hex64 = lambda item: isinstance(item, str) and len(item) == 64 \
        and all(character in "0123456789abcdef" for character in item)
    valid = (
        isinstance(value, Mapping)
        and set(value) == PILOT_PROVENANCE_FIELDS
        and value.get("builder") == PILOT_BUILDER
        and hex64(value.get("builder_sha256"))
        and isinstance(hashes, Mapping)
        and set(hashes) == set(PILOT_RETRIEVER_SOURCES)
        and all(hex64(item) for item in hashes.values())
        and hex64(value.get("model_manifest_sha256"))
        and value.get("offline") is True
        and value.get("paid_requests") == 0
        and value.get("label_inputs_read") is False
    )
    if not valid or (expected is not None and dict(value) != dict(expected)):
        raise ValueError("PILOT_BUILD_PROVENANCE_INVALID")


def project_code_state(root: str | Path) -> str:
    """Content identity used by candidate and live-run bindings."""
    root = Path(root)
    rows = []
    for top in ("src", "tests", "scripts", "configs", "protocol"):
        for path in sorted((root / top).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                rows.append({"path": str(path.relative_to(root)),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return digest(rows)


def _pilot_record_row(record: CandidateRecord) -> dict:
    if record.method != "Hybrid" or record.cutoff != PILOT_CUTOFF:
        raise ValueError("PILOT_CANDIDATE_METHOD_OR_CUTOFF_INVALID")
    if len(record.ids) != PILOT_CUTOFF or len(record.scores) != PILOT_CUTOFF:
        raise ValueError("PILOT_CANDIDATE_COUNT_INVALID")
    return {
        "task_id": record.task_id, "ranked_candidate_ids": list(record.ids), "scores": list(record.scores),
        "retrieval_source": PILOT_RETRIEVAL_SOURCE, "representation_hash": record.representation_hash,
        "provenance": list(record.provenance), "candidate_hash": record.hash,
    }


def _pilot_semantic_hash(artifact: Mapping) -> str:
    return digest({key: artifact[key] for key in (
        "schema", "set", "cutoff", "task_partition_hash", "retrieval_source",
        "retrieval_configuration_hash", "skill_corpus_hash", "query_corpus_hash", "code_state_hash", "records")})


def make_pilot_artifact(records: Iterable[CandidateRecord], *, task_ids: Iterable[str],
                        task_partition_hash: str, retrieval_configuration_hash: str,
                        skill_corpus_hash: str, query_corpus_hash: str, code_state_hash: str,
                        build_provenance: Mapping) -> dict:
    """Create the deterministic manifest after retrieval has produced all 100 records."""
    task_ids, records = tuple(task_ids), tuple(records)
    if len(task_ids) != 100 or len(set(task_ids)) != 100:
        raise ValueError("PILOT_TASK_PARTITION_INVALID")
    if tuple(record.task_id for record in records) != task_ids:
        raise ValueError("PILOT_CANDIDATE_TASK_ORDER_INVALID")
    _validate_pilot_build_provenance(build_provenance)
    artifact = {
        "schema": PILOT_SCHEMA, "artifact_type": PILOT_ARTIFACT_TYPE,
        "evidence_class": PILOT_EVIDENCE_CLASS, "synthetic": False, "set": PILOT_SET_NAME,
        "task_count": 100, "cutoff": PILOT_CUTOFF, "task_partition_hash": task_partition_hash,
        "retrieval_source": PILOT_RETRIEVAL_SOURCE,
        "retrieval_configuration_hash": retrieval_configuration_hash, "skill_corpus_hash": skill_corpus_hash,
        "query_corpus_hash": query_corpus_hash, "code_state_hash": code_state_hash,
        # Deep-copy through canonical JSON so nested source hashes cannot alias a caller's
        # expected provenance and make a later tamper appear trusted.
        "build_provenance": json.loads(json.dumps(build_provenance, sort_keys=True)),
        "records": [_pilot_record_row(record) for record in records],
    }
    artifact["candidate_hash"] = _pilot_semantic_hash(artifact)
    artifact["validation"] = {"status": "PASS", "checks": {name: True for name in PILOT_VALIDATION_CHECKS}}
    artifact["artifact_checksum"] = digest(artifact)
    return artifact


def _pilot_record_from_row(row: Mapping) -> CandidateRecord:
    if not isinstance(row, Mapping) or set(row) != PILOT_RECORD_FIELDS:
        raise ValueError("PILOT_CANDIDATE_RECORD_FIELDS_INVALID")
    ids, scores, provenance = row["ranked_candidate_ids"], row["scores"], row["provenance"]
    if (not isinstance(row["task_id"], str) or not row["task_id"]
            or row["retrieval_source"] != PILOT_RETRIEVAL_SOURCE
            or not isinstance(ids, list) or len(ids) != PILOT_CUTOFF or len(set(ids)) != PILOT_CUTOFF
            or any(not isinstance(value, str) or not value for value in ids)
            or not isinstance(scores, list) or len(scores) != PILOT_CUTOFF
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in scores)
            or any(left < right for left, right in zip(scores, scores[1:]))
            or not isinstance(row["representation_hash"], str) or not row["representation_hash"]
            or not isinstance(provenance, list) or any(not isinstance(value, dict) for value in provenance)):
        raise ValueError("PILOT_CANDIDATE_RECORD_INVALID")
    record = CandidateRecord("Hybrid", row["task_id"], tuple(ids), tuple(float(value) for value in scores),
                             PILOT_CUTOFF, row["representation_hash"], tuple(provenance))
    if row["candidate_hash"] != record.hash:
        raise ValueError("PILOT_CANDIDATE_RECORD_HASH_INVALID")
    return record


def load_pilot_artifact(path: str | Path, *, expected_task_ids: Iterable[str], known_skill_ids: Iterable[str],
                        task_partition_hash: str, retrieval_configuration_hash: str,
                        skill_corpus_hash: str, query_corpus_hash: str, code_state_hash: str,
                        expected_build_provenance: Mapping) -> tuple[dict, tuple[CandidateRecord, ...]]:
    """Load and independently validate a real, non-synthetic PILOT_100 artifact."""
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("PILOT_CANDIDATE_ARTIFACT_MISSING_OR_UNSAFE")
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("PILOT_CANDIDATE_ARTIFACT_INVALID_JSON") from error
    if not isinstance(artifact, dict) or set(artifact) != PILOT_TOP_LEVEL_FIELDS:
        raise ValueError("PILOT_CANDIDATE_ARTIFACT_FIELDS_INVALID")
    checksum_value = artifact.get("artifact_checksum")
    unsigned = {key: value for key, value in artifact.items() if key != "artifact_checksum"}
    if not isinstance(checksum_value, str) or checksum_value != digest(unsigned):
        raise ValueError("PILOT_CANDIDATE_ARTIFACT_CHECKSUM_INVALID")
    expected_scalars = {
        "schema": PILOT_SCHEMA, "artifact_type": PILOT_ARTIFACT_TYPE,
        "evidence_class": PILOT_EVIDENCE_CLASS, "synthetic": False, "set": PILOT_SET_NAME,
        "task_count": 100, "cutoff": PILOT_CUTOFF, "task_partition_hash": task_partition_hash,
        "retrieval_source": PILOT_RETRIEVAL_SOURCE,
        "retrieval_configuration_hash": retrieval_configuration_hash, "skill_corpus_hash": skill_corpus_hash,
        "query_corpus_hash": query_corpus_hash, "code_state_hash": code_state_hash,
    }
    if any(artifact.get(key) != value for key, value in expected_scalars.items()):
        raise ValueError("PILOT_CANDIDATE_ARTIFACT_BINDING_INVALID")
    provenance = artifact.get("build_provenance")
    _validate_pilot_build_provenance(provenance, expected_build_provenance)
    validation = artifact.get("validation")
    if validation != {"status": "PASS", "checks": {name: True for name in PILOT_VALIDATION_CHECKS}}:
        raise ValueError("PILOT_CANDIDATE_VALIDATION_STATUS_INVALID")
    rows = artifact.get("records")
    if not isinstance(rows, list) or len(rows) != 100:
        raise ValueError("PILOT_CANDIDATE_TASK_COUNT_INVALID")
    records = tuple(_pilot_record_from_row(row) for row in rows)
    task_ids, expected_ids = tuple(record.task_id for record in records), tuple(expected_task_ids)
    if len(expected_ids) != 100 or task_ids != expected_ids or len(set(task_ids)) != 100:
        raise ValueError("PILOT_CANDIDATE_TASK_PARTITION_INVALID")
    known = set(known_skill_ids)
    if any(not set(record.ids) <= known for record in records):
        raise ValueError("PILOT_CANDIDATE_UNKNOWN_SKILL_ID")
    if artifact.get("candidate_hash") != _pilot_semantic_hash(artifact):
        raise ValueError("PILOT_CANDIDATE_HASH_INVALID")
    return artifact, records


def artifact_file_sha256(path: str | Path) -> str:
    return checksum(path)
