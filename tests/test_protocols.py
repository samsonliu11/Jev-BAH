import json
import shutil

import pytest

from jevbah_public import protocols as P, RESEARCH_CORE


@pytest.mark.parametrize("rid", ["CALIBRATION_600", "FINAL_1000"])
def test_public_param_checks_equal_frozen_loader(rid):
    assert P._check_params(RESEARCH_CORE, rid) == P.frozen.load(RESEARCH_CORE, rid)
    assert P.load(rid) == P.frozen.load(RESEARCH_CORE, rid)


def test_fresh_loads_with_public_redacted_preregistration():
    p = P.load("FRESH_1000")
    assert p["fresh_preregistration_verification"] == "PUBLIC_REDACTED_COPY"
    assert p["fresh_preregistration_sha256"] == "bc08a205c701a0b580558c1f82cff6252352980b2d2d6e2fbb0586d4e8e033af"
    assert len(p["task_ids"]) == 1000 and p["design"] == "ONLINE_PRIMARY_THEN_COUNTERFACTUAL_COMPLETION"


@pytest.fixture()
def core_copy(tmp_path):
    dst = tmp_path / "research_core"
    shutil.copytree(RESEARCH_CORE, dst, ignore=shutil.ignore_patterns("__pycache__", "tests"))
    return dst


def test_changed_bound_code_is_refused(core_copy):
    f = core_copy / "src/jev_bah/calibrated/confirmatory.py"
    f.write_text(f.read_text() + "\n# modified\n")
    with pytest.raises(ValueError, match="FRESH_BOUND_CODE_CHANGED"):
        P.load("FRESH_1000", core_copy)


def test_changed_redacted_seal_is_refused(core_copy):
    f = core_copy / "protocol" / P.REDACTED_V2
    d = json.loads(f.read_text())
    d["public_redaction"]["original_sha256"] = "0" * 64
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="FRESH_PREREGISTRATION_SEAL_MISMATCH"):
        P.load("FRESH_1000", core_copy)


def test_changed_protocol_parameter_is_refused(core_copy):
    f = core_copy / "protocol/CALIBRATED_SVOC/FINAL_1000.json"
    d = json.loads(f.read_text())
    d["cutoff"] = 10
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="RESEARCH_PROTOCOL_CHANGED_OR_UNSAFE"):
        P.load("FINAL_1000", core_copy)


def test_custom_protocol_is_labelled_and_rehashed():
    base = P.load("FRESH_1000")
    c = P.custom_protocol(base, base["task_ids"][:25], label="t")
    assert c["experiment_mode"] == "CUSTOM" and c["preregistered"] is False
    assert c["protocol_sha256"] != base["protocol_sha256"] and c["task_count"] == c["max_requests"] == 25
    with pytest.raises(ValueError):
        P.custom_protocol(base, [], label="t")
    with pytest.raises(ValueError):
        P.custom_protocol(P.load("FINAL_1000"), base["task_ids"][:5], label="t")


def test_custom_protocol_hash_does_not_depend_on_the_install_folder():
    base = P.load("FRESH_1000")
    moved = dict(base, recalibrated_model_path="/elsewhere/protocol/CALIBRATED_SVOC/FRESH_1000_RECALIBRATED_VOC.json")
    a = P.custom_protocol(base, base["task_ids"][:10], label="t")
    b = P.custom_protocol(moved, base["task_ids"][:10], label="t")
    assert a["protocol_sha256"] == b["protocol_sha256"]
    assert b["recalibrated_model_path"] == moved["recalibrated_model_path"]
    assert P.custom_protocol(base, base["task_ids"][:10], label="u")["protocol_sha256"] != a["protocol_sha256"]


def test_independence_audit():
    assert P.independence()["status"] == "SEALED_ID_AND_FAMILY_DISJOINT"
