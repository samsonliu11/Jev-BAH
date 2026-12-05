from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

from ..common import checksum


@dataclass(frozen=True)
class CalibrationBinding:
    status: str
    model_hash: str | None = None
    feature_schema_hash: str | None = None
    training_split_hash: str | None = None
    provider_version: str | None = None
    price_version: str | None = None
    index_hash: str | None = None
    corpus_hash: str | None = None
    candidate_config_hash: str | None = None
    calibration_artifact_hash: str | None = None
    evaluation_protocol_version: str | None = None
    verified: bool = False

    @property
    def deployable(self) -> bool:
        return self.status == "CALIBRATED" and self.verified and all((
            self.model_hash, self.feature_schema_hash, self.training_split_hash,
            self.provider_version, self.price_version, self.index_hash, self.corpus_hash,
            self.candidate_config_hash, self.calibration_artifact_hash,
            self.evaluation_protocol_version))

    @classmethod
    def load(cls, path: str | Path, runtime_identity: Mapping[str, str], *,
             expected_artifact_hash: str) -> "CalibrationBinding":
        artifact_path = Path(path)
        payload = json.loads(artifact_path.read_text())
        required = {"status", "model_hash", "feature_schema_hash", "training_split_hash", "provider_version",
                    "price_version", "index_hash", "corpus_hash", "candidate_config_hash",
                    "evaluation_protocol_version"}
        if set(payload) != required or payload["status"] != "CALIBRATED":
            raise ValueError("invalid calibration artifact schema")
        if any(runtime_identity.get(key) != payload[key] for key in required - {"status"}):
            raise ValueError("calibration artifact does not match runtime identity")
        artifact_hash = checksum(artifact_path)
        if not expected_artifact_hash or artifact_hash != expected_artifact_hash:
            raise ValueError("calibration artifact seal mismatch")
        return cls(**payload, calibration_artifact_hash=artifact_hash, verified=True)


def calibration_metrics(probabilities: list[float], outcomes: list[int], *, bins: int = 10) -> dict:
    import math

    if len(probabilities) != len(outcomes) or not probabilities:
        raise ValueError("paired calibration data required")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities) or any(y not in {0, 1} for y in outcomes):
        raise ValueError("invalid probabilities/outcomes")
    n = len(outcomes)
    brier = sum((p - y) ** 2 for p, y in zip(probabilities, outcomes)) / n
    eps = 1e-12
    log_loss = -sum(y * math.log(max(eps, p)) + (1 - y) * math.log(max(eps, 1 - p))
                    for p, y in zip(probabilities, outcomes)) / n
    cells: Mapping[int, list[tuple[float, int]]] = {}
    for p, y in zip(probabilities, outcomes):
        cells.setdefault(min(bins - 1, int(p * bins)), []).append((p, y))
    ece = sum(len(cell) / n * abs(sum(p for p, _ in cell) / len(cell) - sum(y for _, y in cell) / len(cell))
              for cell in cells.values())
    return {"brier_score": brier, "log_loss": log_loss, "ece": ece}

