"""Public edition: the two preflight checks the frozen algorithm uses, copied verbatim from V9.8.2.

Research-server deployment checks (server root, owner-approval store, release staging, worker evidence) were removed;
the public edition runs locally and never contacts a server."""
from __future__ import annotations

import json
from pathlib import Path

from ..common import checksum

PREREGISTERED_SETS = ("PILOT_100", "CALIBRATION_600", "FINAL_1000")


def verify_model_manifest(model_root: str | Path, manifest_path: str | Path) -> dict:
    root = Path(model_root).resolve()
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    checked = []
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if root != path and root not in path.parents:
            raise ValueError("MODEL_MANIFEST_PATH_TRAVERSAL")
        actual = checksum(path)
        if actual != expected:
            raise ValueError("MODEL_FILE_HASH_MISMATCH:" + name)
        checked.append(name)
    return {"model": manifest["model"], "revision": manifest["revision"],
            "manifest_sha256": checksum(manifest_path), "files_verified": len(checked)}


def verify_preregistration(project_root: str | Path) -> dict:
    """Fail closed unless the sealed prospective preregistration, its frozen task lists and the exposure registry
    are byte-identical to what was sealed, the sets are disjoint, and the sealed method identity equals the
    configuration actually loaded.  This authorises nothing; it only proves the protocol was not altered."""
    from .experiment import RuntimeConfig
    project = Path(project_root)
    root = project / "protocol"
    prereg_path = root / "V9_PROSPECTIVE_PREREGISTRATION.json"
    seal_path = root / "V9_PROSPECTIVE_PREREGISTRATION.json.sha256"
    if not prereg_path.is_file() or not seal_path.is_file() or prereg_path.is_symlink() or seal_path.is_symlink():
        raise ValueError("PREREGISTRATION_MISSING")
    seal = seal_path.read_text().split()[0]
    if checksum(prereg_path) != seal:
        raise ValueError("PREREGISTRATION_SEAL_MISMATCH")
    prereg = json.loads(prereg_path.read_text())
    if prereg.get("schema") != "jev-bah-v9-prospective-preregistration-1" or prereg.get("execution_status") != "NOT_EXECUTED":
        raise ValueError("PREREGISTRATION_SCHEMA_OR_STATUS_INVALID")
    members: dict[str, set[str]] = {}
    for name in PREREGISTERED_SETS:
        entry = prereg["sets"][name]
        path = root / entry["file"]
        if path.name != entry["file"] or not path.is_file() or path.is_symlink() or checksum(path) != entry["sha256"]:
            raise ValueError("PREREGISTERED_TASK_LIST_MISMATCH:" + name)
        ids = path.read_text().split()
        if len(ids) != entry["n"] or len(set(ids)) != len(ids):
            raise ValueError("PREREGISTERED_TASK_LIST_MISMATCH:" + name)
        members[name] = set(ids)
    if (members["PILOT_100"] & members["CALIBRATION_600"] or members["PILOT_100"] & members["FINAL_1000"]
            or members["CALIBRATION_600"] & members["FINAL_1000"]):
        raise ValueError("PREREGISTERED_SETS_OVERLAP")
    registry = prereg["data"]["exposure_registry"]
    registry_path = root / registry["file"]
    if not registry_path.is_file() or checksum(registry_path) != registry["sha256"]:
        raise ValueError("EXPOSURE_REGISTRY_MISMATCH")
    config = RuntimeConfig.load(project)
    identity = prereg["method_identity"]
    if (identity["config_hash"] != config.config_hash or identity["retrieval_config_hash"] != config.retrieval_config_hash
            or identity["model"] != config.values["jev_choice.yaml"]["model"]):
        raise ValueError("PREREGISTRATION_METHOD_IDENTITY_MISMATCH")
    return {"status": "SEALED_NOT_EXECUTED", "sha256": seal, "sets": {name: len(ids) for name, ids in members.items()},
            "config_hash": config.config_hash, "retrieval_config_hash": config.retrieval_config_hash,
            "paid_authorization": prereg["paid_authorization"]}
