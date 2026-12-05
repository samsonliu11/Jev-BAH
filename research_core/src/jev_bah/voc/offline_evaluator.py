"""Offline policy evaluation on the R7 paired table (evidence level B for every routed policy).

Identifiability: every routing policy here chooses, per task, between the OBSERVED H0 selection and the OBSERVED H1
selection.  Both were executed for all 100 tasks in R7, so every counterfactual outcome, cost and latency used below
is a recorded value - nothing is imputed.  (A policy needing a Jev call that never happened - a different prompt,
model or arm - would be NOT_IDENTIFIABLE and is not evaluated.)

Pre-declared scenario grid (sensitivity scenarios, NOT accepted research weights):
  V   in {0.001, 0.01, 0.10, 1.00, 10.00} USD per correct selection
  r_t in {0, 1e-5, 1e-4, 1e-3} USD per second  (none / low ≈ $0.036 per hour / medium ≈ $0.36 per hour / high ≈ $3.60
          per hour of added waiting)
Primary scenario for hypothesis tests, fixed in advance: V = 0.10 USD, r_t = 1e-4 USD/s.
"""
from __future__ import annotations

import numpy as np

from .calibrator import FOLDS, PRIMARY_SEED, brier, ece, out_of_fold, reliability
from .controller import UtilityWeights, heuristic_route, task_utility, voc
from .features import FEATURE_NAMES
from .oracle_bound import OracleOutcomes
from .statistics import holm, mcnemar_exact, paired_bootstrap, pareto_front

V_GRID = (0.001, 0.01, 0.10, 1.00, 10.00)
RT_GRID = (0.0, 1e-5, 1e-4, 1e-3)
RT_LABELS = {0.0: "none", 1e-5: "low", 1e-4: "medium", 1e-3: "high"}
PRIMARY = (0.10, 1e-4)
STABILITY_SEEDS = tuple(range(1, 21))


def arrays(rows):
    X = np.array([[r["features"][f] for f in FEATURE_NAMES] for r in rows], float)
    get = lambda k: np.array([r[k] for r in rows], float)                       # noqa: E731
    return X, get("y_rag").astype(int), get("y_jev").astype(int), get("c_jev"), get("t_rag"), get("t_jev")


def route_policies(rows, oof, w: UtilityWeights, *, controller_overhead_s: np.ndarray) -> dict:
    n = len(rows)
    routes = {"B0_ALWAYS_RAG": ["RAG"] * n, "B1_ALWAYS_JEV": ["JEV"] * n,
              "B2_HEURISTIC": [heuristic_route(r["features"]) for r in rows]}
    routes["B3_VOC_MYOPIC"] = ["JEV" if voc(oof["gain"][i], 0.0, oof["exp_cost"][i], oof["exp_latency"][i], w) > 0
                               else "RAG" for i in range(n)]
    routes["B4_VOC_RISK_AWARE"] = ["JEV" if voc(oof["gain_lower"][i], 0.0, oof["exp_cost"][i], oof["exp_latency"][i], w) > 0
                                   else "RAG" for i in range(n)]
    routes["B5_ORACLE"] = OracleOutcomes(rows).routes(w, purpose="OFFLINE_UPPER_BOUND_ONLY")
    return routes


def realise(rows, route, w, *, overhead=None):
    y, x, c, t, u = [], [], [], [], []
    for i, r in enumerate(rows):
        jev = route[i] == "JEV"
        extra = 0.0 if overhead is None else float(overhead[i])
        yi, ci, ti = (r["y_jev"], r["c_jev"], r["t_jev"]) if jev else (r["y_rag"], 0.0, r["t_rag"])
        ti += extra
        y.append(yi); x.append(r["x_jev"] if jev else r["x_rag"]); c.append(ci); t.append(ti)
        u.append(task_utility(yi, ci, ti, w))
    return {k: np.array(v, float) for k, v in (("y", y), ("x", x), ("c", c), ("t", t), ("u", u))}


def summarise(real, route, base_rag, base_jev, oracle):
    n = len(route)
    jev = sum(r == "JEV" for r in route)
    hits = real["y"].sum()
    return {"accuracy_hit_at_1": float(real["y"].mean()), "required_set_exact": float(real["x"].mean()),
            "usd_per_task": float(real["c"].mean()), "latency_s_per_task": float(real["t"].mean()),
            "utility": float(real["u"].mean()), "jev_invocation_rate": jev / n,
            "jev_calls": jev, "requests_saved_vs_always_jev": n - jev,
            "usd_per_correct": float(real["c"].sum() / hits) if hits else None,
            "delta_utility_vs_rag": float(real["u"].mean() - base_rag["u"].mean()),
            "delta_utility_vs_jev": float(real["u"].mean() - base_jev["u"].mean()),
            "regret_vs_oracle": float(oracle["u"].mean() - real["u"].mean())}


def evaluate(rows, *, overhead_s=None) -> dict:
    X, y_rag, y_jev, c_jev, t_rag, t_jev = arrays(rows)
    overhead = np.zeros(len(rows)) if overhead_s is None else np.asarray(overhead_s, float)
    oof = out_of_fold(X, y_rag, y_jev, c_jev, t_jev, seed=PRIMARY_SEED, folds=FOLDS)
    scenarios, per_task_primary = [], None
    for V in V_GRID:
        for rt in RT_GRID:
            w = UtilityWeights(V, rt)
            routes = route_policies(rows, oof, w, controller_overhead_s=overhead)
            real = {p: realise(rows, routes[p], w, overhead=overhead if p in ("B2_HEURISTIC", "B3_VOC_MYOPIC",
                                                                                  "B4_VOC_RISK_AWARE") else None)
                    for p in routes}
            metrics = {p: summarise(real[p], routes[p], real["B0_ALWAYS_RAG"], real["B1_ALWAYS_JEV"], real["B5_ORACLE"])
                       for p in routes}
            ci = {}
            for p in ("B2_HEURISTIC", "B3_VOC_MYOPIC", "B4_VOC_RISK_AWARE"):
                for base in ("B0_ALWAYS_RAG", "B1_ALWAYS_JEV"):
                    b = paired_bootstrap(real[p]["u"], real[base]["u"], resamples=2000)
                    ci[f"{p}_vs_{base}"] = {k: b[k] for k in ("mean_diff", "ci_low", "ci_high")}
            b = paired_bootstrap(real["B1_ALWAYS_JEV"]["u"], real["B0_ALWAYS_RAG"]["u"], resamples=2000)
            ci["B1_ALWAYS_JEV_vs_B0_ALWAYS_RAG"] = {k: b[k] for k in ("mean_diff", "ci_low", "ci_high")}
            scenarios.append({"V_usd": V, "r_t_usd_per_s": rt, "r_t_label": RT_LABELS[rt], "metrics": metrics,
                              "utility_delta_ci95": ci})
            if (V, rt) == PRIMARY:
                per_task_primary = {"routes": routes, "real": {p: {k: v.tolist() for k, v in real[p].items()} for p in real}}
    #statistics at the pre-declared primary scenario
    real = {p: {k: np.array(v) for k, v in d.items()} for p, d in per_task_primary["real"].items()}
    tests, pvals = {}, {}
    for p in ("B1_ALWAYS_JEV", "B2_HEURISTIC", "B3_VOC_MYOPIC", "B4_VOC_RISK_AWARE"):
        for base in ("B0_ALWAYS_RAG", "B1_ALWAYS_JEV"):
            if p == base:
                continue
            key = f"{p}_vs_{base}"
            tests[key] = {"accuracy": paired_bootstrap(real[p]["y"], real[base]["y"]),
                          "utility": paired_bootstrap(real[p]["u"], real[base]["u"]),
                          "mcnemar": mcnemar_exact(real[p]["y"], real[base]["y"])}
            pvals[key] = tests[key]["mcnemar"]["p_value"]
    for key, adj in holm(pvals).items():
        tests[key]["mcnemar"]["p_holm"] = adj
    #calibration / predictability (exploratory oof)
    d = y_jev - y_rag
    disc = d != 0
    from sklearn.metrics import roc_auc_score
    calib = {"status_deployable": "NOT_CALIBRATED", "status_research": "EXPLORATORY_OOF_ON_EVALUATED_SET",
             "ece_p_rag": ece(oof["p_rag"], y_rag), "ece_p_jev": ece(oof["p_jev"], y_jev),
             "brier_p_rag": brier(oof["p_rag"], y_rag), "brier_p_jev": brier(oof["p_jev"], y_jev),
             "brier_base_rate_rag": brier(np.full(len(y_rag), y_rag.mean()), y_rag),
             "brier_base_rate_jev": brier(np.full(len(y_jev), y_jev.mean()), y_jev),
             "gain_reliability": reliability(oof["gain"], d, bins=5),
             "p_rag_reliability": reliability(oof["p_rag"], y_rag, bins=5),
             "p_jev_reliability": reliability(oof["p_jev"], y_jev, bins=5),
             "auc_gain_predicts_jev_only_correct_among_discordant":
                 float(roc_auc_score((d[disc] > 0).astype(int), oof["gain"][disc])) if disc.sum() and len(set((d[disc] > 0).tolist())) == 2 else None,
             "discordant_tasks": int(disc.sum())}
    #stability of B3/B4 over oof seeds at the primary scenario
    w = UtilityWeights(*PRIMARY)
    stab = {"B3_VOC_MYOPIC": [], "B4_VOC_RISK_AWARE": []}
    for seed in STABILITY_SEEDS:
        o = out_of_fold(X, y_rag, y_jev, c_jev, t_jev, seed=seed, folds=FOLDS)
        r = route_policies(rows, o, w, controller_overhead_s=overhead)
        for p in stab:
            stab[p].append(float(realise(rows, r[p], w, overhead=overhead)["u"].mean()))
    stability = {p: {"seeds": len(v), "min": min(v), "max": max(v), "mean": float(np.mean(v))} for p, v in stab.items()}
    return {"oof": {k: v.tolist() for k, v in oof.items()}, "scenarios": scenarios, "primary": PRIMARY,
            "per_task_primary": per_task_primary, "tests_primary": tests, "calibration": calib,
            "oof_seed_stability_primary": stability}


def pareto(metric_rows: dict) -> dict:
    return pareto_front({name: (m["usd_per_task"], m["accuracy_hit_at_1"]) for name, m in metric_rows.items()
                         if m.get("usd_per_task") is not None and m.get("accuracy_hit_at_1") is not None})
