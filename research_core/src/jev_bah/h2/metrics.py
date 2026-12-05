"""Post-selection evaluation for the H2_REMEDIATION_V1 profile (called only after every selection is final).

Gold semantics (frozen preregistration): SkillRet gold is a REQUIRED SET of 1-3 skills.
  strict_hit_at_1            selected[0] ∈ gold (label agreement; secondary metric)
  required_set_exact_success set(selected) == set(gold)  (PRIMARY metric); a single-output arm can reach it only on
                             single-gold tasks, so its ceiling is max_exact_single_output = share of |gold| == 1.
Both are reported; neither replaces the other.  Abstention counts as incorrect in all-task metrics.
"""
from __future__ import annotations

from decimal import Decimal


def evaluate(rows: list[dict], gold: dict, candidates: dict, *, arms, usage: dict | None = None,
             input_price_per_million=Decimal("0.042")) -> dict:
    n = len(rows)
    single = sum(len(gold[r["task_id"]]) == 1 for r in rows)
    out = {"tasks": n,
           "candidate_any_hit_at_20": sum(bool(set(gold[r["task_id"]]) & set(candidates[r["task_id"]])) for r in rows) / n,
           "required_set_recall_at_20": sum(set(gold[r["task_id"]]) <= set(candidates[r["task_id"]]) for r in rows) / n,
           "max_exact_single_output": single / n, "per_arm": {}}
    h0_hits = {r["task_id"]: bool(r["arms"]["H0"]["selected_ids"]) and r["arms"]["H0"]["selected_ids"][0] in gold[r["task_id"]]
               for r in rows}
    for arm in arms:
        hits = answered = exact = overrides = 0
        seconds = []
        for r in rows:
            sel = r["arms"][arm]["selected_ids"]
            answered += bool(sel)
            hit = bool(sel) and sel[0] in set(gold[r["task_id"]])
            hits += hit
            exact += set(sel) == set(gold[r["task_id"]])
            overrides += bool(sel) and sel[0] != r["arms"]["H0"]["selected_ids"][0]
            value = r["arms"][arm].get("seconds")
            seconds.append(None if value is None else float(value))
        errors_h0, errors = n - sum(h0_hits.values()), n - hits
        row = {"strict_hit_at_1": hits / n, "required_set_exact_success": exact / n, "answered": answered,
               "abstention_rate": (n - answered) / n, "coverage": answered / n,
               "answered_accuracy": hits / answered if answered else None,
               "decision_override_rate_vs_h0": overrides / n,
               "error_reduction_vs_h0": (errors_h0 - errors) / errors_h0 if errors_h0 else None,
               "latency_seconds_mean": "NOT_MEASURED" if None in seconds else sum(seconds) / n}
        use = (usage or {}).get(arm)
        if use is not None:
            usd = Decimal(use["input_tokens"]) * input_price_per_million / Decimal(1_000_000)
            row.update({"physical_api_calls": use["physical"], "input_tokens": use["input_tokens"],
                        "output_tokens": use["output_tokens"], "usd_input_only": str(usd),
                        "usd_per_correct_selection": str(usd / hits) if hits else None})
        else:
            row.update({"physical_api_calls": "NOT_MEASURED", "input_tokens": "NOT_MEASURED",
                        "output_tokens": "NOT_MEASURED", "usd_input_only": "NOT_MEASURED",
                        "usd_per_correct_selection": "NOT_MEASURED"})
        out["per_arm"][arm] = row
    return out
