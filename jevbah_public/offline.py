from __future__ import annotations

import json
import math
from pathlib import Path

from . import DATA_DIR, ensure_core_on_path

ensure_core_on_path()

RECORDS = DATA_DIR / "frozen_records"
ROUNDS = ("CALIBRATION_600", "FINAL_1000", "FRESH_1000")
EVIDENCE = "HISTORICAL_LIVE_RECORDS_DERIVED"


def load_records(round_id: str) -> list[dict]:
    path = RECORDS / f"{round_id}_paired_derived.jsonl"
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _json(name: str):
    return json.loads((RECORDS / name).read_text())


def compare(a, b, *, rel=1e-12, abs_=1e-12, path="$", out=None, limit=20):
    """Structural equality with float tolerance."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}")
        for k in sorted(set(a) & set(b)):
            compare(a[k], b[k], rel=rel, abs_=abs_, path=f"{path}.{k}", out=out, limit=limit)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, rel=rel, abs_=abs_, path=f"{path}[{i}]", out=out, limit=limit)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isclose(a, b, rel_tol=rel, abs_tol=abs_) or (math.isnan(a) and math.isnan(b))):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def _check(name: str, recomputed, reference, **tol) -> dict:
    diffs = compare(recomputed, reference, **tol)
    return {"check": name, "status": "PASS" if not diffs else "FAIL", "differences": diffs}


def reproduce_fresh() -> dict:
    from jev_bah.calibrated.evaluation import routes, evaluate
    from jev_bah.calibrated.confirmation import frozen_scores
    from jev_bah.calibrated.confirmatory import analyze
    from . import protocols
    protocol = protocols.load("FRESH_1000")
    model = json.loads((DATA_DIR / "models/CALIBRATION_600_calibrated_model.json").read_text())
    recal = json.loads(Path(protocol["recalibrated_model_path"]).read_text())
    records = load_records("FRESH_1000")
    if [r["task_id"] for r in records] != protocol["task_ids"]:
        raise ValueError("FRESH_RECORD_ORDER_DIFFERS_FROM_SEALED_ORDER")
    summary = _json("RUN_SUMMARIES.json")["FRESH_1000"]
    ref_routes = _json("FRESH_1000_frozen_routes.json")
    decision = routes(model, records)
    checks = [_check("FRESH routes from features", {"routes": decision["routes"], "decisions": decision["decisions"]},
                     {"routes": ref_routes["routes"], "decisions": ref_routes["decisions"]})]
    scores = frozen_scores(model, recal, records)
    checks.append(_check("FRESH confirmatory scores", scores, _json("FRESH_1000_confirmatory_scores.json")))
    analysis = analyze(records, scores, protocol, recal, stage_a_physical=summary["stage_a_physical_requests"])
    ref = _json("FRESH_1000_confirmatory_analysis.json")
    #sealed v2 hash
    checks.append(_check("FRESH confirmatory analysis H1-H5", analysis, ref))
    report = evaluate(records, ref_routes, classification="FRESH_PAIRED_OBSERVATIONS_FROZEN_POLICY_REPLAY")
    checks.append(_check("FRESH frozen-policy evaluation", report, _json("FRESH_1000_evaluation.json")))
    online_routes = sum(r["online_route"] == "JEV" for r in records)
    checks.append({"check": "Phase A routes equal stage-A dispatch (from records vs run summary)",
                   "status": "PASS" if online_routes == summary["stage_a_physical_requests"] else "FAIL",
                   "differences": [] if online_routes == summary["stage_a_physical_requests"] else [f"{online_routes} != {summary['stage_a_physical_requests']}"]})
    return {"round_id": "FRESH_1000", "evidence_class": EVIDENCE, "analysis": analysis, "evaluation": report, "checks": checks,
            "run_summary": summary}


def reproduce_final() -> dict:
    from jev_bah.calibrated.evaluation import routes, evaluate
    model = json.loads((DATA_DIR / "models/CALIBRATION_600_calibrated_model.json").read_text())
    records = load_records("FINAL_1000")
    ref_routes = _json("FINAL_1000_frozen_routes.json")
    decision = routes(model, records)
    checks = [_check("FINAL routes from features", {"routes": decision["routes"], "decisions": decision["decisions"]},
                     {"routes": ref_routes["routes"], "decisions": ref_routes["decisions"]})]
    report = evaluate(records, ref_routes, classification="INDEPENDENT_PAIRED_OBSERVATIONS_FROZEN_POLICY_REPLAY")
    checks.append(_check("FINAL frozen-policy evaluation", report, _json("FINAL_1000_evaluation.json")))
    return {"round_id": "FINAL_1000", "evidence_class": EVIDENCE, "evaluation": report, "checks": checks,
            "run_summary": _json("RUN_SUMMARIES.json")["FINAL_1000"]}


def reproduce_calibration() -> dict:
    """Refit CALIBRATION_600 and compare every parameter."""
    from jev_bah.calibrated.models import fit_calibration
    from . import protocols
    protocol = protocols.load("CALIBRATION_600")
    records = load_records("CALIBRATION_600")
    shipped = json.loads((DATA_DIR / "models/CALIBRATION_600_calibrated_model.json").read_text())
    s = _json("RUN_SUMMARIES.json")["CALIBRATION_600"]
    receipt = {"reconciled": s["reconciled"], "unknown_usd": s["unknown_usd"], "fake_provider": False, "verified_execution": True}
    fitted = fit_calibration(records, protocol, receipt)
    #parameters must match exactly
    skip = {"records_sha256", "receipt_sha256", "model_sha256", "fitted_utc", "created_utc", "task_ids_sha256"}
    a = {k: v for k, v in fitted.items() if k not in skip}
    b = {k: v for k, v in shipped.items() if k not in skip}
    common = sorted(set(a) & set(b))
    checks = [_check("CALIBRATION_600 refit parameters (models, bootstrap, out-of-fold, thresholds)",
                     {k: a[k] for k in common}, {k: b[k] for k in common}, rel=1e-9, abs_=1e-12)]
    only = sorted(set(a) ^ set(b))
    return {"round_id": "CALIBRATION_600", "evidence_class": EVIDENCE, "checks": checks, "fields_compared": common,
            "fields_not_compared": sorted(skip & (set(fitted) | set(shipped))), "field_set_difference": only,
            "run_summary": s}


def property_checks(round_id: str) -> list[dict]:
    """Empirical checks of the propositions' premises."""
    from decimal import Decimal
    import numpy as np
    rows = load_records(round_id)
    n = len(rows)
    out = []

    def add(name, ok):
        out.append({"check": name, "status": "PASS" if ok else "FAIL"})

    add("finite candidate space: exactly 20 unique candidates per task",
        all(len(r["candidates"]) == 20 == len(set(r["candidates"])) for r in rows))
    add("candidate coverage: Hit@1 implies a gold skill among the 20 candidates",
        all(r[a + "_correct"] <= (r["candidate_recall"] > 0) for r in rows for a in ("rag", "jev")))
    add("fixed-order selection: RAG returns the first element of the fixed candidate ranking",
        all(list(r["rag_selected"]) == [r["candidates"][0]] for r in rows))
    rag = np.array([r["rag_correct"] for r in rows])
    jev = np.array([r["jev_correct"] for r in rows])
    oracle = np.maximum(rag, jev).mean()
    ev_name = f"{round_id}_evaluation.json"
    if (RECORDS / ev_name).exists():
        ev = _json(ev_name)
        add("observed two-action oracle bounds every routing policy (Hit@1)",
            all(m["hit_at_1"] <= oracle + 1e-12 for m in ev["metrics"].values()))
    summary = _json("RUN_SUMMARIES.json")[round_id]
    settled = sum((Decimal(str(r["jev_usd"])) for r in rows if r.get("jev_usd") is not None), Decimal(0))
    add("internal ledger exposure: per-task settled USD sums to the ledger total, nothing unresolved, below the programme cap",
        settled == Decimal(summary["settled_usd"]) and Decimal(summary["unknown_usd"]) == 0
        and settled + Decimal(summary["unknown_usd"]) <= Decimal("40"))
    if round_id == "FRESH_1000":
        n_a = sum(r["jev_stage"] == "A" for r in rows)
        n_b = sum(r["jev_stage"] == "B" for r in rows)
        add("finite phase-level termination: Phase A dispatches = tasks routed to Jev, Phase B = bypassed tasks, "
            "at most one dispatch per task and at most n in total",
            n_a == sum(r["online_route"] == "JEV" for r in rows) == summary["stage_a_physical_requests"]
            and n_b == n - n_a and n_a + n_b == summary["physical_requests"] <= n
            and all(r["jev_stage"] in ("A", "B") for r in rows))
        c = budget_curve(round_id)
        add("exact-budget allocation endpoints: B = 0 equals Always-RAG, B = n equals Always-Jev",
            all(abs(v[0] - c["always_rag"]) < 1e-12 and abs(v[-1] - c["always_jev"]) < 1e-12 for v in c["curves"].values()))
    return out


def reproduce(rounds=ROUNDS, progress=None) -> dict:
    out = {"schema": "jev-bah-public-offline-reproduction-1", "evidence_class": EVIDENCE,
           "note": "Offline Reproduction from frozen records (no API request)",
           "rounds": {}}
    fns = {"FRESH_1000": reproduce_fresh, "FINAL_1000": reproduce_final, "CALIBRATION_600": reproduce_calibration}
    for rid in rounds:
        if progress:
            progress(rid, "start")
        try:
            out["rounds"][rid] = fns[rid]()
        except Exception as exc:  #reported as a failed check
            out["rounds"][rid] = {"round_id": rid, "checks": [{"check": "reproduction", "status": "ERROR",
                                                              "differences": [type(exc).__name__ + ": " + str(exc)[:300]]}]}
        if progress:
            progress(rid, "done")
    for rid in rounds:
        if "checks" in out["rounds"][rid] and out["rounds"][rid].get("evidence_class"):
            out["rounds"][rid]["property_checks"] = property_checks(rid)
    checks = [c for r in out["rounds"].values() for c in r["checks"]]
    out["checks_passed"] = sum(c["status"] == "PASS" for c in checks)
    out["checks_total"] = len(checks)
    out["status"] = "REPRODUCED" if checks and all(c["status"] == "PASS" for c in checks) else "NOT_REPRODUCED"
    return out


def headline(result: dict) -> dict:
    """Headline FRESH_1000 numbers from the recomputed analysis."""
    fr = result["rounds"].get("FRESH_1000", {})
    a = fr.get("analysis")
    if not a:
        return {}
    h1 = a["H1_estimation_online_gate_vs_always_jev"]
    h2 = a["H2_online_skipping"]
    h3 = a["H3_matched_budget_voc_vs_gate"]
    cq = h1["cost_quality"]
    return {"tasks": a["n"], "always_rag_hit_at_1": a["descriptive"]["always_rag_hit"], "always_jev_hit_at_1": a["descriptive"]["always_jev_hit"],
            "online_agreement_gate_hit_at_1": a["descriptive"]["online_agreement_gate_hit"],
            "oracle_two_action_hit_at_1": a["descriptive"]["oracle_two_action"], "repair_regression_matrix": a["descriptive"]["matrix"],
            "phase_a_jev_calls": h2["routed_to_jev"], "phase_a_bypass": h2["skipped"], "phase_b_completion_calls": h2["skipped"],
            "skip_rate": h2["skip_rate"], "skip_rate_wilson95": h2["skip_rate_wilson95"], "H2_decision": h2["decision"],
            "H1_hit_difference_gate_minus_jev": h1["mean_diff"], "H1_ci95": h1["ci95"], "H1_mcnemar_p": h1.get("p_value"),
            "usd_always_jev": cq.get("jev_usd_always_jev"), "usd_online_gate": cq.get("jev_usd_online_gate"),
            "H3_decision_at_392": h3["decision_at_392"],
            "H3": {b: {"voc_hit": h3[b]["voc_hit"], "gate_hit": h3[b]["gate_hit"], "holm_p": h3[b]["holm_p"]} for b in ("228", "392", "659")},
            "H4_aubc_difference": a["H4_aubc_similarity_minus_cal_voc"]["difference"],
            "H5_status": a["H5_recalibrated_voc_exploratory"]["status"]}


def budget_curve(round_id: str = "FRESH_1000") -> dict:
    """Matched-budget Hit@1 for the frozen priority orders."""
    import numpy as np
    from jev_bah.calibrated.confirmatory import order, batch_hits
    records = load_records(round_id)
    scores = _json("FRESH_1000_confirmatory_scores.json") if round_id == "FRESH_1000" else None
    if scores is None:
        return {}
    import hashlib
    tie = [int(hashlib.sha256(("jev-bah-e01-tie|" + t).encode()).hexdigest()[:12], 16) for t in scores["task_ids"]]
    rag = np.array([r["rag_correct"] for r in records])
    jev = np.array([r["jev_correct"] for r in records])
    orders = {"Agreement Gate (margin)": order(scores["AGREEMENT_GATE_MARGIN"], tie), "Myopic VOC (CAL)": order(scores["CAL_GAIN"], tie),
              "Similarity Gate": order(scores["SIMILARITY_GATE"], tie)}
    budgets = list(range(0, len(records) + 1, 25))
    if budgets[-1] != len(records):
        budgets.append(len(records))
    curves = {name: [float(batch_hits(o, rag, jev, b).mean()) for b in budgets] for name, o in orders.items()}
    return {"budgets": budgets, "curves": curves, "always_rag": float(rag.mean()), "always_jev": float(jev.mean()),
            "oracle": float(np.maximum(rag, jev).mean())}
