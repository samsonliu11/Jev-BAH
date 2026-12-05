"""Calibration pipeline for H2_SELECTIVE_VOC_V1 (separate from the controller; never fit on an evaluation split).

Input records (one per CALIBRATION task; produced offline from an authorised calibration run):
  {task_id, hybrid_margin, h0_correct, jev_correct, jev_settled_usd, jev_latency_s,
   [verify_correct, verify_settled_usd, verify_latency_s]}
``hybrid_margin`` is the only routing feature in V1 and is decision-time observable (decision_features()).
Outcomes (h0_correct, jev_correct, ...) come from the calibration split's Gold and are used ONLY here.

Estimator (per margin bin, quantile edges, deterministic):
  p_h0, p_jev                    empirical success rates (reported with a cross-validated reliability table)
  delta_mean                     mean of the paired per-task difference d = jev_correct - h0_correct, d in {-1,0,1}
  delta_lower                    one-sided Hoeffding lower bound: delta_mean - 2*sqrt(ln(1/delta)/(2n))
                                 (range of d is 2; holds without distributional assumptions)
  cost_usd, latency_s            per-task means of the action's settled USD and wall seconds
Status CALIBRATED only when the split is an allowed calibration split and every bin has >= min_per_bin tasks.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from ..common import digest
from ..retrieval.candidate_store import CandidateRecord

VERSION = "jev-bah-h2-svoc-calibration-1"
FEATURE_SCHEMA = {"version": 1, "features": [
    {"name": "hybrid_margin", "definition": "scores[0] - scores[1] of the frozen Hybrid RRF Top-20; "
                                            "scores[0] if one candidate; 0.0 if none", "unit": "RRF score"}]}
FEATURE_SCHEMA_HASH = digest(FEATURE_SCHEMA)
# sha256 of the preregistered task-id files (protocol/V9_PROSPECTIVE_PREREGISTRATION.json "sets")
ALLOWED_SPLITS = {"CALIBRATION_600": "65fb33f05fb3f761bdc3560c2f96cc8346ad056f8183bee2836115e5bcb5b742"}
FORBIDDEN_SPLITS = {"PILOT_100": "77dcb0116415caa71721e7e1c4a11c9a57482a317b2b8ac30db036cf6ba9eb53",
                    "FINAL_1000": "cca46045a643f9c3cd6cc1949213be47d47b38d34782d31f80c6933d2e5a6bc1"}
SYNTHETIC = "SYNTHETIC_TEST_ONLY"


def decision_features(record: CandidateRecord) -> dict:
    scores = [float(s) for s in record.scores]
    margin = scores[0] - scores[1] if len(scores) > 1 else (scores[0] if scores else 0.0)
    return {"hybrid_margin": margin}


def hoeffding_lower(mean: float, n: int, delta: float, value_range: float = 2.0) -> float:
    return mean - value_range * math.sqrt(math.log(1.0 / delta) / (2.0 * n))


def _check_records(records: list[dict], with_verify: bool) -> None:
    seen = set()
    for row in records:
        if not isinstance(row.get("task_id"), str) or row["task_id"] in seen:
            raise ValueError("CALIBRATION_RECORD_TASK_ID_INVALID_OR_DUPLICATE")
        seen.add(row["task_id"])
        keys = ["h0_correct", "jev_correct"] + (["verify_correct"] if with_verify else [])
        if any(row.get(k) not in (0, 1) or type(row.get(k)) is not int for k in keys):
            raise ValueError("CALIBRATION_OUTCOME_MUST_BE_0_OR_1")
        nums = ["hybrid_margin", "jev_settled_usd", "jev_latency_s"] + (
            ["verify_settled_usd", "verify_latency_s"] if with_verify else [])
        if any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k]) for k in nums):
            raise ValueError("CALIBRATION_NUMERIC_FIELD_INVALID")
        if any(row[k] < 0 for k in nums if k != "hybrid_margin"):
            raise ValueError("CALIBRATION_COST_OR_LATENCY_NEGATIVE")
        forbidden = {k for k in row if any(w in k.casefold() for w in ("gold", "label", "skill_id", "selected"))}
        if forbidden:
            raise ValueError("CALIBRATION_RECORD_CONTAINS_NON_FEATURE_FIELDS:" + ",".join(sorted(forbidden)))


def _edges(values: list[float], n_bins: int) -> list[float]:
    ordered = sorted(values)
    cuts = [ordered[min(len(ordered) - 1, (len(ordered) * k) // n_bins)] for k in range(1, n_bins)]
    return sorted(set(cuts))


def bin_index(edges: list[float], margin: float) -> int:
    return sum(margin >= edge for edge in edges)


def _fold(task_id: str, folds: int) -> int:
    return int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % folds


def fit(records: Iterable[Mapping], *, split_name: str, split_sha256: str, n_bins: int = 5, delta: float = 0.10,
        min_per_bin: int = 30, folds: int = 5) -> dict:
    records = [dict(r) for r in records]
    if split_sha256 in FORBIDDEN_SPLITS.values() or split_name in FORBIDDEN_SPLITS:
        raise ValueError("CALIBRATION_ON_EVALUATION_SPLIT_FORBIDDEN:" + split_name)
    synthetic = split_name == SYNTHETIC
    if not synthetic and ALLOWED_SPLITS.get(split_name) != split_sha256:
        raise ValueError("CALIBRATION_SPLIT_NOT_PREREGISTERED_FOR_CALIBRATION")
    if not records or type(n_bins) is not int or n_bins < 1 or not 0 < delta < 1 or folds < 2:
        raise ValueError("CALIBRATION_PARAMETERS_INVALID")
    with_verify = all("verify_correct" in r for r in records)
    _check_records(records, with_verify)
    edges = _edges([r["hybrid_margin"] for r in records], n_bins)
    groups: dict[int, list[dict]] = {}
    for row in records:
        groups.setdefault(bin_index(edges, row["hybrid_margin"]), []).append(row)

    def summarise(rows):
        n = len(rows)
        out = {"n": n, "p_h0": sum(r["h0_correct"] for r in rows) / n, "p_jev": sum(r["jev_correct"] for r in rows) / n,
               "cost_usd_jev": sum(r["jev_settled_usd"] for r in rows) / n,
               "latency_s_jev": sum(r["jev_latency_s"] for r in rows) / n}
        out["delta_mean_jev"] = out["p_jev"] - out["p_h0"]
        out["delta_lower_jev"] = hoeffding_lower(out["delta_mean_jev"], n, delta)
        if with_verify:
            p_verify = sum(r["verify_correct"] for r in rows) / n
            out.update({"p_verify": p_verify, "delta_mean_verify": p_verify - out["p_h0"],
                        "delta_lower_verify": hoeffding_lower(p_verify - out["p_h0"], n, delta),
                        "cost_usd_verify": sum(r["verify_settled_usd"] for r in rows) / n,
                        "latency_s_verify": sum(r["verify_latency_s"] for r in rows) / n})
        return out

    bins = [{"bin": k, **summarise(groups[k])} for k in sorted(groups)]
    # cross-fitted reliability of p_h0 / p_jev (bin rates estimated without the held-out fold)
    reliability = {"h0": [], "jev": []}
    sq = {"h0": 0.0, "jev": 0.0}
    for f in range(folds):
        train = [r for r in records if _fold(r["task_id"], folds) != f]
        test = [r for r in records if _fold(r["task_id"], folds) == f]
        for key, field in (("h0", "h0_correct"), ("jev", "jev_correct")):
            rate = {}
            for row in train:
                rate.setdefault(bin_index(edges, row["hybrid_margin"]), []).append(row[field])
            prior = sum(r[field] for r in train) / len(train) if train else 0.5
            for row in test:
                values = rate.get(bin_index(edges, row["hybrid_margin"]))
                predicted = sum(values) / len(values) if values else prior
                reliability[key].append((predicted, row[field]))
                sq[key] += (predicted - row[field]) ** 2

    def ece(pairs, buckets=10):
        total, error = len(pairs), 0.0
        for b in range(buckets):
            members = [(p, y) for p, y in pairs if min(buckets - 1, int(p * buckets)) == b]
            if members:
                error += len(members) / total * abs(sum(p for p, _ in members) / len(members)
                                                    - sum(y for _, y in members) / len(members))
        return error

    diagnostics = {"cross_fitted_folds": folds,
                   "ece_p_h0": ece(reliability["h0"]), "ece_p_jev": ece(reliability["jev"]),
                   "brier_p_h0": sq["h0"] / len(records), "brier_p_jev": sq["jev"] / len(records),
                   "min_bin_n": min(b["n"] for b in bins)}
    enough = diagnostics["min_bin_n"] >= min_per_bin
    status = ("SYNTHETIC_NOT_DEPLOYABLE" if synthetic else "CALIBRATED" if enough else "INSUFFICIENT_DATA")
    body = {"schema": VERSION, "status": status, "feature_schema": FEATURE_SCHEMA,
            "feature_schema_hash": FEATURE_SCHEMA_HASH, "split": {"name": split_name, "sha256": split_sha256},
            "data_sha256": digest(sorted(records, key=lambda r: r["task_id"])), "n_records": len(records),
            "parameters": {"n_bins": n_bins, "delta": delta, "min_per_bin": min_per_bin, "folds": folds,
                           "bound": "one-sided Hoeffding on d=jev_correct-h0_correct in {-1,0,1}"},
            "edges": edges, "bins": bins, "verify_estimated": with_verify, "diagnostics": diagnostics}
    return {**body, "artifact_sha256": digest(body)}


def verify_artifact(artifact: Mapping, expected_sha256: str | None = None) -> dict:
    body = {k: v for k, v in artifact.items() if k != "artifact_sha256"}
    if artifact.get("schema") != VERSION or digest(body) != artifact.get("artifact_sha256"):
        raise ValueError("CALIBRATION_ARTIFACT_INTEGRITY")
    if expected_sha256 is not None and artifact["artifact_sha256"] != expected_sha256:
        raise ValueError("CALIBRATION_ARTIFACT_NOT_THE_APPROVED_ONE")
    if artifact.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
        raise ValueError("CALIBRATION_FEATURE_SCHEMA_MISMATCH")
    if artifact["split"]["sha256"] in FORBIDDEN_SPLITS.values():
        raise ValueError("CALIBRATION_ON_EVALUATION_SPLIT_FORBIDDEN")
    return dict(artifact)


def load_artifact(path: str | Path, expected_sha256: str | None = None) -> dict:
    return verify_artifact(json.loads(Path(path).read_text()), expected_sha256)


def lookup(artifact: Mapping, margin: float) -> dict:
    index = bin_index(artifact["edges"], margin)
    for row in artifact["bins"]:
        if row["bin"] == index:
            return row
    raise ValueError("CALIBRATION_BIN_MISSING")
