import hashlib
import json

from jevbah_public import RESEARCH_CORE, DATA_DIR, RELEASE_ROOT

MANIFEST = json.loads((RESEARCH_CORE / "FROZEN_CODE_MANIFEST.json").read_text())
ALGORITHM_DIRS = ("calibrated", "controller", "evaluation", "h2", "provider", "retrieval", "selection", "voc")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_every_copied_file_matches_its_manifest_hash():
    for row in MANIFEST["files"]:
        assert sha(RELEASE_ROOT / row["path"]) == row["current_sha256"], row["path"]
        if row["status"] == "VERBATIM":
            assert row["current_sha256"] == row["original_sha256"], row["path"]


def test_algorithm_modules_are_verbatim():
    patched = {r["path"] for r in MANIFEST["files"] if r["status"] == "PATCHED" and "/src/" in r["path"]}
    assert patched == {"research_core/src/jev_bah/controller/budget_guard.py", "research_core/src/jev_bah/runtime/__init__.py",
                       "research_core/src/jev_bah/runtime/ledger_adapter.py", "research_core/src/jev_bah/runtime/preflight.py"}
    for row in MANIFEST["files"]:
        parts = row["path"].split("/")
        if len(parts) > 3 and parts[2] == "jev_bah" and parts[3] in ALGORITHM_DIRS and row["path"] not in patched:
            assert row["status"] == "VERBATIM", row["path"]
    for row in MANIFEST["files"]:
        for ch in row.get("changes", []):
            assert ch["category"].split("+")[0].split(" ")[0] in ("PORTABILITY", "SECURITY", "BUG_FIX"), ch


def test_shipped_paths_cover_every_algorithm_module():
    listed = {r["path"] for r in MANIFEST["files"]}
    for py in (RESEARCH_CORE / "src/jev_bah").rglob("*.py"):
        assert str(py.relative_to(RELEASE_ROOT)) in listed, py


def test_calibrated_model_is_bound_to_unchanged_feature_and_router_code():
    from jev_bah.calibrated.models import validate_model
    model = json.loads((DATA_DIR / "models/CALIBRATION_600_calibrated_model.json").read_text())
    validate_model(model)   #raises if bound source changed


def test_preregistration_seal_and_method_identity():
    from jev_bah.runtime.preflight import verify_preregistration
    assert verify_preregistration(RESEARCH_CORE)["status"] == "SEALED_NOT_EXECUTED"


def test_fresh_bound_code_hashes():
    from jevbah_public.protocols import REDACTED_V2, PUBLIC_CODE_MAP
    reg = json.loads((RESEARCH_CORE / "protocol" / REDACTED_V2).read_text())
    for rel, digest in reg["code_binding"].items():
        assert sha(RESEARCH_CORE / PUBLIC_CODE_MAP[rel]) == digest


def test_records_manifest_hashes():
    m = json.loads((DATA_DIR / "frozen_records/RECORDS_MANIFEST.json").read_text())
    for name, info in m["files"].items():
        assert sha(DATA_DIR / "frozen_records" / name) == info["sha256"], name


def test_frozen_retrieval_constants():
    from jevbah_public import protocols
    p = protocols.load("FRESH_1000")
    assert p["rag"] == {"bm25_b": 0.75, "bm25_k1": 1.2, "dense_batch_size": 32, "depth": 100, "rrf_constant": 60}
    assert p["cutoff"] == 20 and p["model"] == "jev-1.14.0" and p["provider_retries"] == 0
