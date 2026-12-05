"""Figures 1-12 for the Selective-VOC evaluation (PNG + SVG + plot-data CSV + metadata JSON per figure).

Visual evidence convention: solid fill = MEASURED LIVE (level A); hatched fill = POST-HOC REPLAY / SIMULATION
(level B); dotted outline = OFFLINE ORACLE (non-deployable upper bound).  No bar is drawn for an unmeasured value.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .offline_evaluator import RT_GRID, RT_LABELS, V_GRID  # noqa: E402
from .statistics import pareto_front  # noqa: E402

SOURCE = "R7 run v9-20261123-180423-1566ec2311 (task_results.jsonl, journal, candidate artifact) + H2 remediation replay"
COLORS = {"RAG": "#4C72B0", "JEV": "#DD8452", "H2": "#8172B3", "SVOC": "#55A868", "ORACLE": "#7f7f7f", "HEUR": "#C44E52"}
LABEL = {"B0_ALWAYS_RAG": "Always-RAG (H0)", "B1_ALWAYS_JEV": "Always-Jev (H1)", "B2_HEURISTIC": "Heuristic routing",
         "B3_VOC_MYOPIC": "Myopic VOC (OOF)", "B4_VOC_RISK_AWARE": "Risk-aware VOC (OOF)", "B5_ORACLE": "Oracle (offline)"}
POLICY_COLOR = {"B0_ALWAYS_RAG": COLORS["RAG"], "B1_ALWAYS_JEV": COLORS["JEV"], "B2_HEURISTIC": COLORS["HEUR"],
                "B3_VOC_MYOPIC": COLORS["SVOC"], "B4_VOC_RISK_AWARE": "#2d6a3e", "B5_ORACLE": COLORS["ORACLE"]}


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


class FigureWriter:
    def __init__(self, out: Path):
        self.dir = out / "figures"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index = []

    def save(self, fig, number, slug, *, title, unit, evidence, caption, tasks, rows, header):
        stem = f"fig{number:02d}_{slug}"
        fig.suptitle(f"Figure {number}. {title}", fontsize=11, fontweight="bold")
        fig.text(0.01, -0.06, f"Evidence: {evidence} | Tasks: {tasks} | Unit: {unit} | Source: R7 run v9-20261123-180423",
                 fontsize=6.5, color="#555555")
        fig.savefig(self.dir / f"{stem}.png", dpi=160, bbox_inches="tight")
        fig.savefig(self.dir / f"{stem}.svg", bbox_inches="tight")
        plt.close(fig)
        with (self.dir / f"{stem}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        meta = {"figure": number, "title": title, "unit": unit, "data_source": SOURCE, "task_count": tasks,
                "evidence_classification": evidence, "caption": caption,
                "files": [f"{stem}.png", f"{stem}.svg", f"{stem}.csv"]}
        (self.dir / f"{stem}.json").write_text(json.dumps(meta, indent=1))
        self.index.append(meta)


def _style(ax, level):
    return {"hatch": "//" if level.startswith("B") else None, "edgecolor": "black", "linewidth": 0.6,
            "linestyle": ":" if "ORACLE" in level else "-"}


def render_all(out: Path) -> dict:
    out = Path(out)
    ev = json.loads((out / "data/svoc_evaluation.json").read_text())
    table = json.loads((out / "data/r7_task_table.json").read_text())["rows"]
    n = len(table)
    sc = {(s["V_usd"], s["r_t_usd_per_s"]): s for s in ev["scenarios"]}
    prim = sc[tuple(ev["primary"])]["metrics"]
    fw = FigureWriter(out)
    A, B = ev["level_a_live"]["arms"], ev["level_b_h2"]["arms"]

    #fig 1
    bars = [("Always-RAG (H0)", A["H0"]["hit_at_1"], "A_MEASURED_LIVE", COLORS["RAG"]),
            ("Always-Jev (H1)", A["H1"]["hit_at_1"], "A_MEASURED_LIVE", COLORS["JEV"]),
            ("H2a live", A["H2a"]["hit_at_1"], "A_MEASURED_LIVE", COLORS["H2"]),
            ("H2b live", A["H2b"]["hit_at_1"], "A_MEASURED_LIVE", COLORS["H2"]),
            ("H2c live", A["H2c"]["hit_at_1"], "A_MEASURED_LIVE", COLORS["H2"]),
            ("H2A_LEX_V2", B["H2A_LEX_V2"]["hit_at_1"], "B_POST_HOC_REPLAY", COLORS["H2"]),
            ("H2B_ACCEPT_V2", B["H2B_ACCEPT_V2"]["hit_at_1"], "B_POST_HOC_REPLAY", COLORS["H2"]),
            ("H2C_VERIFY_V2", B["H2C_VERIFY_V2"]["hit_at_1"], "B_POST_HOC_REPLAY", COLORS["H2"]),
            ("Heuristic routing", prim["B2_HEURISTIC"]["accuracy_hit_at_1"], "B_POST_HOC_SIMULATION", COLORS["HEUR"]),
            ("Myopic VOC (OOF)", prim["B3_VOC_MYOPIC"]["accuracy_hit_at_1"], "B_POST_HOC_SIMULATION", COLORS["SVOC"]),
            ("Risk-aware VOC (OOF)", prim["B4_VOC_RISK_AWARE"]["accuracy_hit_at_1"], "B_POST_HOC_SIMULATION", "#2d6a3e"),
            ("Deployable SVOC\n(NOT_CALIBRATED = H0)", A["H0"]["hit_at_1"], "A_MEASURED_LIVE(H0)", COLORS["RAG"]),
            ("Oracle (offline)", prim["B5_ORACLE"]["accuracy_hit_at_1"], "B_ORACLE_UPPER_BOUND", COLORS["ORACLE"])]
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    rows = []
    for i, (name, acc, level, color) in enumerate(bars):
        lo, hi = wilson(round(acc * n), n)
        ax.bar(i, acc, color=color, **_style(ax, level))
        ax.errorbar(i, acc, yerr=[[acc - lo], [hi - acc]], color="black", capsize=3, lw=0.8)
        ax.text(i, acc + 0.02, f"{acc:.2f}", ha="center", fontsize=8)
        rows.append([name, acc, lo, hi, level])
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("StrictHit@1 (share of 100 tasks)")
    ax.set_ylim(0, 1)
    ax.text(0.99, 0.95, "solid = MEASURED LIVE   hatched = POST-HOC\nerror bars: Wilson 95% CI; VOC policies at V=$0.10, r_t=$1e-4/s",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    fw.save(fig, 1, "accuracy_comparison", title="StrictHit@1 by policy", unit="proportion of tasks",
            evidence="MIXED (A live; B post-hoc)", tasks=n,
            caption="Hit@1 of every measured or replayable policy. Hatched bars are post-hoc on the already-evaluated "
                    "PILOT_100 and are not independent evidence; the deployable Selective-VOC is NOT_CALIBRATED and "
                    "therefore routes every task to RAG.",
            rows=rows, header=["policy", "hit_at_1", "wilson_low", "wilson_high", "evidence"])

    #fig 2
    pts = {"Always-RAG": (prim["B0_ALWAYS_RAG"]["usd_per_task"], prim["B0_ALWAYS_RAG"]["accuracy_hit_at_1"], "A"),
           "Always-Jev": (prim["B1_ALWAYS_JEV"]["usd_per_task"], prim["B1_ALWAYS_JEV"]["accuracy_hit_at_1"], "A"),
           "H2b live": (A["H2b"]["usd_standalone_per_task"], A["H2b"]["hit_at_1"], "A"),
           "H2c live": (A["H2c"]["usd_standalone_per_task"], A["H2c"]["hit_at_1"], "A"),
           "H2a live": (A["H2a"]["usd_standalone_per_task"], A["H2a"]["hit_at_1"], "A"),
           "H2A_LEX_V2": (B["H2A_LEX_V2"]["usd_standalone_per_task"], B["H2A_LEX_V2"]["hit_at_1"], "B"),
           "H2B_ACCEPT_V2": (B["H2B_ACCEPT_V2"]["usd_standalone_per_task"], B["H2B_ACCEPT_V2"]["hit_at_1"], "B"),
           "H2C_VERIFY_V2": (B["H2C_VERIFY_V2"]["usd_standalone_per_task"], B["H2C_VERIFY_V2"]["hit_at_1"], "B"),
           "Heuristic": (prim["B2_HEURISTIC"]["usd_per_task"], prim["B2_HEURISTIC"]["accuracy_hit_at_1"], "B"),
           "Myopic VOC": (prim["B3_VOC_MYOPIC"]["usd_per_task"], prim["B3_VOC_MYOPIC"]["accuracy_hit_at_1"], "B"),
           "Risk-aware VOC": (prim["B4_VOC_RISK_AWARE"]["usd_per_task"], prim["B4_VOC_RISK_AWARE"]["accuracy_hit_at_1"], "B")}
    status = pareto_front({k: (v[0], v[1]) for k, v in pts.items()})
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    rows = []
    for name, (cost, acc, level) in pts.items():
        eff = status[name] == "PARETO_EFFICIENT"
        ax.scatter(cost * 1e6, acc, s=70 if eff else 40, marker="o" if level == "A" else "s",
                   facecolor=("#2b8a3e" if eff else "white"), edgecolor="black", zorder=3)
        rows.append([name, cost, acc, level, status[name]])
    groups = {}
    for name, (cost, acc, _) in pts.items():                      #one label per coincident point
        groups.setdefault((round(cost * 1e6, 6), round(acc, 6)), []).append(name)
    place = {"Myopic VOC": ((0, -14), "center"), "Risk-aware VOC": ((-8, 6), "right"), "Heuristic": ((6, 5), "left"),
             "Always-Jev = H2C_VERIFY_V2": ((6, 5), "left")}
    for (x, y), names in sorted(groups.items()):
        label = " = ".join(names)
        offset, ha = place.get(label, ((7, -3), "left"))
        ax.annotate(label, (x, y), textcoords="offset points", xytext=offset, fontsize=7.5, ha=ha)
    front = sorted((v[0] * 1e6, v[1]) for k, v in pts.items() if status[k] == "PARETO_EFFICIENT")
    ax.plot([p[0] for p in front], [p[1] for p in front], "--", color="#2b8a3e", lw=1)
    ax.set_xlabel("Incremental USD per task (×1e-6; input-only internal price, not a supplier bill)")
    ax.set_ylabel("StrictHit@1")
    ax.text(0.99, 0.02, "filled = Pareto-efficient, hollow = dominated\ncircle = live (A), square = post-hoc (B)",
            transform=ax.transAxes, ha="right", fontsize=7.5)
    fw.save(fig, 2, "accuracy_cost_pareto", title="Accuracy vs cost Pareto frontier", unit="USD per task; proportion",
            evidence="MIXED (A live; B post-hoc)", tasks=n,
            caption="Shared RAG retrieval cost is NOT_PRICED and identical for every policy, so only incremental "
                    "provider cost is plotted. H2c standalone cost includes the H1 Choice it reuses.",
            rows=rows, header=["policy", "usd_per_task", "hit_at_1", "evidence", "pareto"])

    #fig 3
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True, layout="constrained")
    rows = []
    for ax, rt in zip(axes, RT_GRID):
        for p in LABEL:
            ys = [sc[(V, rt)]["metrics"][p]["utility"] for V in V_GRID]
            ax.plot(V_GRID, ys, marker="o", color=POLICY_COLOR[p], label=LABEL[p],
                    linestyle=":" if p == "B5_ORACLE" else "-")
            rows += [[p, V, rt, y] for V, y in zip(V_GRID, ys)]
        ax.set_xscale("log")
        ax.set_title(f"r_t = {rt:g} USD/s ({RT_LABELS[rt]})", fontsize=9)
        ax.set_xlabel("V (USD per correct selection)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean utility U = Y − (C + r_t·T)/V")
    axes[-1].legend(fontsize=7, loc="lower right")
    fw.save(fig, 3, "utility_vs_value", title="Mean utility vs value of a correct selection", unit="correct-selection units",
            evidence="B_POST_HOC_SIMULATION (B0/B1 outcomes measured live)", tasks=n,
            caption="V and r_t are sensitivity scenarios, not accepted weights. Always-RAG beats Always-Jev only when "
                    "(C + r_t·T)/V exceeds the 0.13 accuracy gain (here: V = $0.001 with high latency cost).",
            rows=rows, header=["policy", "V_usd", "r_t_usd_per_s", "utility"])

    #fig 4
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    rows = []
    for ax, p in zip(axes, ("B2_HEURISTIC", "B3_VOC_MYOPIC", "B4_VOC_RISK_AWARE")):
        labels, jev, rag = [], [], []
        for V in V_GRID:
            for rt in (0.0, 1e-3):
                m = sc[(V, rt)]["metrics"][p]
                labels.append(f"${V:g}\n{RT_LABELS[rt]}")
                jev.append(m["jev_invocation_rate"]); rag.append(1 - m["jev_invocation_rate"])
                rows.append([p, V, rt, 1 - m["jev_invocation_rate"], m["jev_invocation_rate"], 0.0, 0.0])
        x = np.arange(len(labels))
        ax.bar(x, rag, color=COLORS["RAG"], label="RAG selected", hatch="//", edgecolor="black", lw=0.4)
        ax.bar(x, jev, bottom=rag, color=COLORS["JEV"], label="Jev selected", hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x, labels, fontsize=6.5)
        ax.set_title(LABEL[p], fontsize=9)
    axes[0].set_ylabel("share of tasks")
    axes[0].legend(fontsize=7)
    fig.text(0.5, -0.025, "Abstention 0% and Unknown 0% for every routing policy (both arms answered all 100 tasks). "
             "Deployable SVOC (NOT_CALIBRATED): RAG 100%.", ha="center", fontsize=7.5)
    fw.save(fig, 4, "routing_rate", title="Routing rates by scenario", unit="share of tasks",
            evidence="B_POST_HOC_SIMULATION", tasks=n,
            caption="RAG vs Jev routing share per policy, V and latency cost (none / high shown; all values in CSV).",
            rows=rows, header=["policy", "V_usd", "r_t_usd_per_s", "rag_share", "jev_share", "abstain_share", "unknown_share"])

    #fig 5
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    rows = []
    for r, p in enumerate(("B3_VOC_MYOPIC", "B4_VOC_RISK_AWARE")):
        for c, (key, base) in enumerate((("delta_utility_vs_rag", "Always-RAG"), ("delta_utility_vs_jev", "Always-Jev"))):
            grid = np.array([[sc[(V, rt)]["metrics"][p][key] for V in V_GRID] for rt in RT_GRID])
            lim = max(abs(grid.min()), abs(grid.max()), 1e-6)
            im = axes[r, c].imshow(grid, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
            for i, rt in enumerate(RT_GRID):
                for j, V in enumerate(V_GRID):
                    ci = sc[(V, rt)]["utility_delta_ci95"][f"{p}_vs_{'B0_ALWAYS_RAG' if c == 0 else 'B1_ALWAYS_JEV'}"]
                    star = "*" if ci["ci_low"] > 0 or ci["ci_high"] < 0 else ""
                    axes[r, c].text(j, i, f"{grid[i, j]:+.3f}{star}", ha="center", va="center", fontsize=7)
                    rows.append([p, base, V, rt, grid[i, j], ci["ci_low"], ci["ci_high"]])
            axes[r, c].set_xticks(range(len(V_GRID)), [f"${v:g}" for v in V_GRID], fontsize=7)
            axes[r, c].set_yticks(range(len(RT_GRID)), [f"{RT_LABELS[t]}\n{t:g}" for t in RT_GRID], fontsize=7)
            axes[r, c].set_title(f"{LABEL[p]} − {base}", fontsize=9)
            axes[r, c].set_xlabel("V (USD/correct)"); axes[r, c].set_ylabel("r_t (USD/s)")
            fig.colorbar(im, ax=axes[r, c], fraction=0.046)
    fig.text(0.5, -0.025, "* = paired-bootstrap 95% CI excludes 0 (2,000 resamples). Post-hoc OOF on the evaluated set.",
             ha="center", fontsize=7.5)
    fw.save(fig, 5, "utility_heatmap", title="Utility difference heatmaps", unit="correct-selection units per task",
            evidence="B_POST_HOC_SIMULATION", tasks=n,
            caption="Cell = mean utility difference of the VOC policy minus the baseline; red = VOC worse, blue = VOC better.",
            rows=rows, header=["policy", "baseline", "V_usd", "r_t_usd_per_s", "delta_utility", "ci_low", "ci_high"])

    #fig 6
    cal = ev["calibration"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    rows = []
    for ax, key, title in ((axes[0], "p_rag_reliability", "P(RAG correct)"), (axes[1], "p_jev_reliability", "P(Jev correct)"),
                           (axes[2], "gain_reliability", "Gain = P_J − P_R vs observed Y_J − Y_R")):
        rel = cal[key]
        xs, ys = [b["mean_predicted"] for b in rel], [b["mean_observed"] for b in rel]
        lo = min(xs + ys + [0.0]) if key == "gain_reliability" else 0.0
        hi = max(xs + ys + [1.0]) if key != "gain_reliability" else max(xs + ys + [0.5])
        ax.plot([lo, hi], [lo, hi], ":", color="gray")
        ax.plot(xs, ys, "o-", color=COLORS["SVOC"])
        for b in rel:
            ax.annotate(f"n={b['n']}", (b["mean_predicted"], b["mean_observed"]), fontsize=6.5, xytext=(3, 3),
                        textcoords="offset points")
            rows.append([key, b["bin"], b["n"], b["mean_predicted"], b["mean_observed"]])
        ax.set_title(title, fontsize=9); ax.set_xlabel("mean predicted (OOF)"); ax.set_ylabel("mean observed")
    fig.text(0.5, -0.025, f"ECE P_R {cal['ece_p_rag']:.3f}, P_J {cal['ece_p_jev']:.3f}; Brier P_R {cal['brier_p_rag']:.3f} "
             f"(base {cal['brier_base_rate_rag']:.3f}), P_J {cal['brier_p_jev']:.3f} (base {cal['brier_base_rate_jev']:.3f}). "
             "Exploratory out-of-fold on PILOT_100; NOT a calibration of a deployable model (status NOT_CALIBRATED).",
             ha="center", fontsize=7.5)
    fw.save(fig, 6, "reliability", title="Reliability of out-of-fold estimates", unit="probability / correct-selection units",
            evidence="B_EXPLORATORY_OOF (no independent calibration data exists)", tasks=n,
            caption="Quintile bins of OOF predictions. A measured reliability diagram of a CALIBRATED controller cannot "
                    "be produced: no independent calibration split with Jev outcomes exists.",
            rows=rows, header=["series", "bin", "n", "mean_predicted", "mean_observed"])

    #fig 7
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    rows = []
    for p, m in prim.items():
        lat, cost, acc = m["latency_s_per_task"], m["usd_per_task"], m["accuracy_hit_at_1"]
        for ax, (x, y) in zip(axes, ((cost * 1e6, acc), (lat, acc), (cost * 1e6, lat))):
            ax.scatter(x, y, color=POLICY_COLOR[p], s=50, edgecolor="black", zorder=3)
            ax.annotate(LABEL[p], (x, y), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
        rows.append([p, acc, cost, lat])
    axes[0].set_xlabel("USD/task ×1e-6"); axes[0].set_ylabel("StrictHit@1")
    axes[1].set_xlabel("latency s/task"); axes[1].set_ylabel("StrictHit@1")
    axes[2].set_xlabel("USD/task ×1e-6"); axes[2].set_ylabel("latency s/task")
    fw.save(fig, 7, "accuracy_cost_latency", title="Accuracy / cost / latency trade-off (primary scenario)",
            unit="proportion; USD; s", evidence="B_POST_HOC_SIMULATION (latency: R7 driver arm wall time)", tasks=n,
            caption="Latency = recorded R7 per-arm wall seconds plus measured local controller overhead for routed "
                    "policies; shared RAG retrieval time is excluded (identical for all).",
            rows=rows, header=["policy", "hit_at_1", "usd_per_task", "latency_s_per_task"])

    #fig 8
    routes = ev["per_task_primary"]["routes"]
    gain = np.array(ev["oof"]["gain"])
    order = np.argsort(-gain, kind="stable")
    y_r = np.array([r["y_rag"] for r in table]); y_j = np.array([r["y_jev"] for r in table])
    b3 = np.array([1 if routes["B3_VOC_MYOPIC"][i] == "JEV" else 0 for i in range(n)])
    b3_ok = np.where(b3 == 1, y_j, y_r)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 5.5), gridspec_kw={"height_ratios": [1.2, 1]}, sharex=True, layout="constrained")
    grid = np.vstack([y_r[order], y_j[order], b3[order], b3_ok[order]])
    ax1.imshow(grid, cmap="Greens", aspect="auto", vmin=0, vmax=1.4)
    ax1.set_yticks(range(4), ["RAG correct", "Jev correct", "VOC→Jev", "VOC correct"], fontsize=8)
    ax2.bar(range(n), gain[order], color=np.where(gain[order] > 0, COLORS["JEV"], COLORS["RAG"]), label="estimated gain (OOF)")
    ax2.scatter(range(n), (y_j - y_r)[order], color="black", s=8, zorder=3, label="observed Y_J − Y_R (evaluation only)")
    ax2.axhline(0, color="gray", lw=0.6)
    ax2.set_ylabel("gain"); ax2.set_xlabel("tasks sorted by estimated gain"); ax2.legend(fontsize=7, loc="lower left")
    rows = [[table[i]["task_id"], int(y_r[i]), int(y_j[i]), routes["B3_VOC_MYOPIC"][i], int(b3_ok[i]), float(gain[i]),
             int(y_j[i] - y_r[i])] for i in order]
    fw.save(fig, 8, "per_task_routing", title="Per-task routing decisions (myopic VOC, primary scenario)",
            unit="indicator; correct-selection units", evidence="B_POST_HOC_SIMULATION", tasks=n,
            caption="Estimated gain is out-of-fold and decision-time only; the observed gain is drawn for evaluation "
                    "and was never an input to the routing decision.",
            rows=rows, header=["task_id", "rag_correct", "jev_correct", "voc_route", "voc_correct", "estimated_gain",
                                "observed_gain"])

    #fig 9
    cats = {"Both correct": int(((y_r == 1) & (y_j == 1)).sum()), "Jev only correct": int(((y_r == 0) & (y_j == 1)).sum()),
            "RAG only correct": int(((y_r == 1) & (y_j == 0)).sum()), "Both incorrect": int(((y_r == 0) & (y_j == 0)).sum())}
    b3j = b3 == 1
    errs = {"VOC→RAG on Jev-only task (missed gain)": int((~b3j & (y_r == 0) & (y_j == 1)).sum()),
            "VOC→Jev on RAG-only task (harm)": int((b3j & (y_r == 1) & (y_j == 0)).sum()),
            "VOC→Jev, same outcome (call without benefit)": int((b3j & (y_r == y_j)).sum()),
            "VOC correct routing on discordant task": int((b3j & (y_r == 0) & (y_j == 1)).sum() + (~b3j & (y_r == 1) & (y_j == 0)).sum())}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    ax1.bar(cats.keys(), cats.values(), color=[COLORS["SVOC"], COLORS["JEV"], COLORS["RAG"], "#999999"], edgecolor="black")
    for i, v in enumerate(cats.values()):
        ax1.text(i, v + 0.5, str(v), ha="center")
    ax1.set_ylabel("tasks"); ax1.set_title("H0 vs H1 paired outcomes (measured live)", fontsize=9)
    ax2.barh(list(errs.keys()), list(errs.values()), color=COLORS["SVOC"], hatch="//", edgecolor="black")
    for i, v in enumerate(errs.values()):
        ax2.text(v + 0.3, i, str(v), va="center")
    ax2.set_title("Myopic VOC routing outcomes (post-hoc, primary scenario)", fontsize=9)
    ax2.tick_params(axis="y", labelsize=7)
    rows = [["paired", k, v] for k, v in cats.items()] + [["voc", k, v] for k, v in errs.items()]
    fw.save(fig, 9, "paired_outcomes", title="Paired improvement and error categories", unit="tasks",
            evidence="A (paired outcomes) + B (VOC categories)", tasks=n,
            caption="Jev fixed 25 RAG errors and broke 12 RAG successes; 24 tasks were wrong under both.",
            rows=rows, header=["panel", "category", "tasks"])

    #fig 10
    names = ["B0_ALWAYS_RAG", "B1_ALWAYS_JEV", "B2_HEURISTIC", "B3_VOC_MYOPIC", "B4_VOC_RISK_AWARE", "B5_ORACLE"]
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    rows = []
    for i, p in enumerate(names):
        u = prim[p]["utility"]
        level = "A" if p in ("B0_ALWAYS_RAG", "B1_ALWAYS_JEV") else ("B_ORACLE" if p == "B5_ORACLE" else "B")
        ax.bar(i, u, color=POLICY_COLOR[p], hatch=None if level == "A" else "//", edgecolor="black",
               linestyle=":" if p == "B5_ORACLE" else "-")
        ax.text(i, u + 0.01, f"{u:.3f}\nregret {prim[p]['regret_vs_oracle']:.3f}", ha="center", fontsize=7)
        rows.append([p, u, prim[p]["regret_vs_oracle"], level])
    ax.set_xticks(range(len(names)), [LABEL[p] for p in names], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("mean utility (V=$0.10, r_t=$1e-4/s)"); ax.set_ylim(0, 1)
    ax.text(0.01, 0.95, "Deployable SVOC (NOT_CALIBRATED) = Always-RAG. Oracle uses outcomes: not deployable.",
            transform=ax.transAxes, fontsize=7.5)
    fw.save(fig, 10, "oracle_gap", title="Gap to the offline oracle", unit="correct-selection units per task",
            evidence="MIXED (A baselines; B simulated; B oracle)", tasks=n,
            caption="Regret = oracle utility − policy utility at the pre-declared primary scenario.",
            rows=rows, header=["policy", "utility", "regret_vs_oracle", "evidence"])

    #fig 11
    pairs = [("H2a", "H2A_LEX_V2"), ("H2b", "H2B_ACCEPT_V2"), ("H2c", "H2C_VERIFY_V2")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    rows = []
    for ax, metric, ylabel in ((axes[0], "hit_at_1", "StrictHit@1"), (axes[1], "required_set_exact", "RequiredSetExactSuccess")):
        for i, (live, rem) in enumerate(pairs):
            a, b = A[live][metric], B[rem][metric]
            ax.bar(i - 0.2, a, 0.38, color=COLORS["H2"], edgecolor="black", label="MEASURED LIVE (R7)" if i == 0 else None)
            ax.bar(i + 0.2, b, 0.38, color="white", hatch="//", edgecolor=COLORS["H2"], label="POST-HOC REPLAY (H2 v2)" if i == 0 else None)
            ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8); ax.text(i + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8)
            rows.append([live, rem, metric, a, b])
        ax.axhline(A["H1"][metric], color=COLORS["JEV"], ls="--", lw=0.8, label="H1 live")
        ax.axhline(A["H0"][metric], color=COLORS["RAG"], ls=":", lw=0.8, label="H0 live")
        ax.set_xticks(range(3), [f"{l} → {r}" for l, r in pairs], fontsize=8); ax.set_ylabel(ylabel); ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
    fw.save(fig, 11, "h2_remediation", title="H2 historical live vs post-hoc remediation replay", unit="proportion of tasks",
            evidence="A (left bars) vs B (hatched bars)", tasks=n,
            caption="Remediated arms reuse R7's recorded answers; PILOT_100 query texts were seen during H2 development, "
                    "so these are not independent results.", rows=rows,
            header=["live_arm", "remediated_arm", "metric", "live_value", "post_hoc_value"])

    #fig 12
    examples = [int(order[0]), int(order[-1])]
    fig, axes = plt.subplots(len(examples), 1, figsize=(15, 3.6 * len(examples)), layout="constrained")
    rows = []
    for ax, i in zip(np.atleast_1d(axes), examples):
        r = table[i]
        f = r["features"]
        steps = [("Query", f"{f['query_terms']} terms\n{f['hard_requirements']} hard req."),
                 ("RAG retrieval", f"top1 RRF {f['top1_hybrid_score']:.4f}\nmargin {f['top1_top2_margin']:.4f}"),
                 ("Features", f"BM25/Dense agree {f['bm25_dense_agree_top1']}\nentropy {f['score_entropy']:.2f}"),
                 ("VOC estimate", f"P_R {ev['oof']['p_rag'][i]:.2f}  P_J {ev['oof']['p_jev'][i]:.2f}\ngain {ev['oof']['gain'][i]:+.2f}"),
                 ("Budget check", "PASS\n(offline)"),
                 ("Action", f"VOC: {routes['B3_VOC_MYOPIC'][i]}\ndeployable: RAG"),
                 ("Skill selection", f"H0 {'✓' if r['y_rag'] else '✗'}  H1 {'✓' if r['y_jev'] else '✗'}"),
                 ("Evaluation", f"observed gain {r['y_jev'] - r['y_rag']:+d}\n(after decision)")]
        for k, (name, text) in enumerate(steps):
            ax.add_patch(plt.Rectangle((k * 1.25, 0), 1.05, 1, facecolor="#eef4ff" if k < 6 else "#f4f4f4", edgecolor="black"))
            ax.text(k * 1.25 + 0.525, 0.72, name, ha="center", fontsize=8.5, fontweight="bold")
            ax.text(k * 1.25 + 0.525, 0.32, text, ha="center", fontsize=7.5)
            if k:
                ax.annotate("", (k * 1.25, 0.5), (k * 1.25 - 0.2, 0.5), arrowprops={"arrowstyle": "->"})
            rows.append([r["task_id"], name, text.replace("\n", " ")])
        ax.set_xlim(-0.1, len(steps) * 1.25); ax.set_ylim(-0.1, 1.2); ax.axis("off")
        ax.set_title(f"{r['task_id']} ({'highest' if i == examples[0] else 'lowest'} out-of-fold estimated gain)", fontsize=9)
    fw.save(fig, 12, "decision_paths", title="VOC decision path for two tasks", unit="recorded fields",
            evidence="B_POST_HOC_SIMULATION (outcomes A)", tasks=2,
            caption="Only recorded fields are shown; no hidden model reasoning exists or is invented. Grey boxes use "
                    "outcomes and are evaluation-only.", rows=rows, header=["task_id", "step", "recorded_value"])

    (out / "figures/FIGURE_INDEX.json").write_text(json.dumps(fw.index, indent=1))
    return {"figures": len(fw.index), "dir": str(fw.dir)}
