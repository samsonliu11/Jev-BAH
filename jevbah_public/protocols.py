from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from . import RESEARCH_CORE, ensure_core_on_path

ensure_core_on_path()

from jev_bah.common import checksum  # noqa: E402
from jev_bah.calibrated import protocol as frozen  # noqa: E402
from jev_bah.runtime.preflight import verify_preregistration  # noqa: E402

ROUNDS = dict(frozen.ROUNDS)
REDACTED_V2 = "FRESH_1000_PREREGISTRATION_V2.PUBLIC_REDACTED.json"
PUBLIC_CODE_MAP = {rel: "src/" + rel.split("/src/", 1)[1] for rel in frozen.FRESH_BOUND}


def _check_params(project: Path, round_id: str) -> dict:
    path = project / "protocol/CALIBRATED_SVOC" / f"{round_id}.json"
    p = json.loads(path.read_text())
    prereg = verify_preregistration(project)
    expected = ROUNDS[round_id]
    split = "train" if round_id == "CALIBRATION_600" else "test"
    if (p["schema"] != frozen.SCHEMA or p["round_id"] != round_id or p["task_count"] != expected or p["max_requests"] != expected
            or p["programme_cap_usd"] != "40" or p["max_usd"] != str(Decimal(expected) * Decimal("0.001376256"))
            or p["paid_execution_enabled"] is not False or p["provider_retries"] != 0 or p["cutoff"] != 20
            or p["model"] != "jev-1.14.0" or p["data_split"] != split or p["features"] != list(frozen.FEATURES)
            or p["primary_utility"] != frozen.PRIMARY or p["sensitivity_scenarios"] != frozen.SCENARIOS
            or p["task_sha256"] != checksum(project / "protocol" / f"{round_id}_task_ids.txt")):
        raise ValueError("RESEARCH_PROTOCOL_CHANGED_OR_UNSAFE")
    return {**p, "protocol_sha256": checksum(path), "preregistration_sha256": prereg["sha256"],
            "task_ids": (project / "protocol" / f"{round_id}_task_ids.txt").read_text().split()}


def verify_fresh_public(project: Path, p: dict) -> dict:
    root = project / "protocol"
    pre = root / REDACTED_V2
    if pre.is_symlink() or not pre.is_file():
        raise ValueError("FRESH_PREREGISTRATION_MISSING")
    reg = json.loads(pre.read_text())
    red = reg.get("public_redaction", {})
    if red.get("original_sha256") != p["preregistration_sha256"] or red.get("status") != "PUBLIC_REDACTED_COPY_NOT_THE_SEALED_FILE":
        raise ValueError("FRESH_PREREGISTRATION_SEAL_MISMATCH")
    if (reg.get("execution_status") != "NOT_EXECUTED" or reg["task_set"]["sha256"] != p["task_sha256"] or reg["round_id"] != "FRESH_1000"
            or reg["design"]["name"] != p.get("design") or reg["design"]["online_policy"] != p.get("online_policy")
            or reg["frozen_inputs"]["recalibrated_model_sha256"] != p["recalibrated_model_sha256"]):
        raise ValueError("FRESH_PREREGISTRATION_TERMS_CHANGED")
    if sorted(reg["code_binding"]) != sorted(frozen.FRESH_BOUND):
        raise ValueError("FRESH_BOUND_CODE_CHANGED")
    for rel, sha in reg["code_binding"].items():
        if checksum(project / PUBLIC_CODE_MAP[rel]) != sha:
            raise ValueError("FRESH_BOUND_CODE_CHANGED")
    recal = root / "CALIBRATED_SVOC/FRESH_1000_RECALIBRATED_VOC.json"
    if recal.is_symlink() or not recal.is_file() or json.loads(recal.read_text()).get("model_sha256") != p["recalibrated_model_sha256"]:
        raise ValueError("FRESH_RECALIBRATED_MODEL_MISSING_OR_CHANGED")
    return {"fresh_preregistration_sha256": p["preregistration_sha256"], "recalibrated_model_path": str(recal),
            "fresh_preregistration_verification": "PUBLIC_REDACTED_COPY"}


def load(round_id: str, project: Path = RESEARCH_CORE) -> dict:
    if round_id not in ROUNDS:
        raise ValueError("RESEARCH_ROUND_UNKNOWN")
    project = Path(project)
    if round_id != "FRESH_1000":
        return frozen.load(project, round_id)
    out = _check_params(project, round_id)
    raw = json.loads((project / "protocol/CALIBRATED_SVOC" / f"{round_id}.json").read_text())  #raw params, as the frozen loader
    out.update(verify_fresh_public(project, raw))
    return out


def custom_protocol(base: dict, task_ids: list[str], *, label: str) -> dict:
    """FRESH_1000 online-gate design on a task subset."""
    from jev_bah.common import digest
    if base["round_id"] != "FRESH_1000":
        raise ValueError("CUSTOM_REQUIRES_FRESH_TEMPLATE")
    n = len(task_ids)
    if not 1 <= n <= 1000 or len(set(task_ids)) != n:
        raise ValueError("CUSTOM_TASK_LIST_INVALID")
    import hashlib
    #the install folder is not part of the design, so the hash is portable
    local = {k: base[k] for k in ("recalibrated_model_path",) if k in base}
    body = {k: v for k, v in base.items() if k not in ("protocol_sha256", "task_ids") and k not in local}
    body.update({"task_count": n, "max_requests": n, "max_usd": str(Decimal(n) * Decimal("0.001376256")),
                 "task_sha256": hashlib.sha256(("\n".join(task_ids) + "\n").encode()).hexdigest(),
                 "experiment_mode": "CUSTOM", "custom_label": label, "preregistered": False})
    return {**body, **local, "task_ids": list(task_ids), "protocol_sha256": digest(body)}


def independence() -> dict:
    """Frozen label-blind independence audit."""
    return frozen.isolation(RESEARCH_CORE)
