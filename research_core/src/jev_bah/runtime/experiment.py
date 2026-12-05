from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..common import checksum, digest


@dataclass(frozen=True)
class ExperimentArm:
    group: str
    method: str
    evidence_class: str
    active: bool


ARMS = (
    ExperimentArm("B0", "BM25", "MEASURED_OFFLINE", True),
    ExperimentArm("B1", "Dense", "MEASURED_OFFLINE", True),
    ExperimentArm("B2", "Frozen Hybrid RAG", "MEASURED_OFFLINE", True),
    ExperimentArm("B3", "Hybrid + Jev Choice", "ENGINEERING_MOCK", True),
    ExperimentArm("B4", "Hybrid + Jev Body-Aware", "ENGINEERING_MOCK", True),
    ExperimentArm("B5", "Hybrid + Structured Verification", "ENGINEERING_MOCK", True),
    ExperimentArm("B6", "Selective Jev-BAH", "SHADOW_ONLY", False),
    ExperimentArm("B7", "Simple Threshold Gate", "SHADOW_ONLY", False),
    ExperimentArm("B8", "Body-aware Non-Jev Control", "ENGINEERING_MOCK", True),
)


@dataclass(frozen=True)
class RuntimeConfig:
    values: dict
    file_hashes: dict[str, str]
    config_hash: str
    retrieval_config_hash: str = ""      #identity of the frozen candidates: hybrid_frozen.yaml only

    @classmethod
    def load(cls, project_root: str | Path) -> "RuntimeConfig":
        root = Path(project_root)
        names = ("hybrid_frozen.yaml", "jev_choice.yaml", "body_verification.yaml",
                 "selective_shadow.yaml", "experiments.yaml")
        values, hashes = {}, {}
        for name in names:
            path = root / "configs" / name
            payload = yaml.safe_load(path.read_text())
            if not isinstance(payload, dict) or not str(payload.get("schema", "")).startswith("jev-bah-v9-"):
                raise ValueError("invalid runtime configuration: " + name)
            values[name] = payload
            hashes[name] = checksum(path)
        hybrid = values["hybrid_frozen.yaml"]
        choice = values["jev_choice.yaml"]
        body = values["body_verification.yaml"]
        shadow = values["selective_shadow.yaml"]
        experiments = values["experiments.yaml"]
        if (hybrid["bm25"]["k1"] != 1.2 or hybrid["bm25"]["b"] != 0.75
                or hybrid["bm25"]["fields"] != ["name", "description[:500]"]
                or hybrid["bm25"]["tokenizer"] != "v6-index_builder.terms"
                or hybrid["hybrid"] != {"rrf_constant": 60, "retrieval_depth": 100, "candidate_cutoff": 20}
                or choice["model"] != "jev-1.14.0" or choice["candidate_cutoff"] != 20
                or body["max_body_chars"] != 2400 or body["max_body_tokens"] != 800
                or body["candidate_depth"] != 20
                or body.get("choice_verification") != {
                    "protocol": "jev-bah-v9-h2c-choice-verification-1",
                    "labels": ["SUPPORTED", "UNSUPPORTED", "UNKNOWN"], "max_verifications": 3,
                    "evidence_budget_bytes": 6000, "no_support_policy": "KEEP_H1_UNLESS_UNSUPPORTED",
                    "suspicious_evidence_policy": "DOWNGRADE_SUPPORTED_TO_UNKNOWN",
                    "input_token_upper_bound": 12000, "output_token_upper_bound": 256,
                    "status": "H2_PROVIDER_CONTRACT_READY_NOT_LIVE_VALIDATED"}
                or body.get("body_choice_control") != {"evidence_budget_bytes": 400, "candidate_depth": 20,
                                                       "input_token_upper_bound": 24576,
                                                       "output_token_upper_bound": 256}
                or choice.get("input_token_upper_bound") != 16000 or choice.get("output_token_upper_bound") != 256
                or shadow["mode"] != "SHADOW_ONLY"
                or any(bool(values[name].get("paid_api_allowed")) for name in names if "paid_api_allowed" in values[name])
                or experiments["seed"] != 20261114):
            raise ValueError("configuration differs from the frozen runtime contract")
        return cls(values, hashes, digest({"files": hashes, "values": values}),
                   digest({"file": hashes["hybrid_frozen.yaml"], "values": hybrid}))

