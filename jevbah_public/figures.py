from __future__ import annotations

import csv
import json
from pathlib import Path

from . import TITLE
from .secrets_store import mask_persisted

POLICY_LABEL = {"ALWAYS_RAG": "Always-RAG", "ALWAYS_JEV": "Always-Jev", "AGREEMENT_GATE": "Agreement Gate",
                "MYOPIC_VOC": "Myopic VOC", "RISK_AWARE_VOC": "Risk-aware VOC"}
POLICY_COLOR = {"ALWAYS_RAG": "#2a78d6", "ALWAYS_JEV": "#eb6834", "AGREEMENT_GATE": "#1baf7a", "MYOPIC_VOC": "#eda100",
                "RISK_AWARE_VOC": "#e87ba4"}
CURVE_COLOR = {"Agreement Gate (margin)": "#1baf7a", "Myopic VOC (CAL)": "#eda100", "Similarity Gate": "#6250d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SOURCE = "Source: frozen {rid} records, recomputed offline."


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "figure.dpi": 100, "savefig.dpi": 200})
    return plt


def _save(fig, out: Path, stem: str, formats) -> list[str]:
    files = []
    for fmt in formats:
        path = out / f"{stem}.{fmt}"
        fig.savefig(path, format=fmt, bbox_inches="tight", metadata={"Creator": TITLE} if fmt in ("png", "pdf", "svg") else None)
        files.append(path.name)
    return files


def hit_by_policy(evaluation: dict, out: Path, rid: str, formats=("png", "pdf", "svg")) -> list[str]:
    plt = _plt()
    pol = [p for p in POLICY_LABEL if p in evaluation["metrics"]]
    vals = [evaluation["metrics"][p]["hit_at_1"] for p in pol]
    calls = [evaluation["metrics"][p]["jev_calls"] for p in pol]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = range(len(pol))
    ax.barh(list(y), vals, color=[POLICY_COLOR[p] for p in pol], height=0.6, edgecolor="white", linewidth=2)
    for i, (v, c) in enumerate(zip(vals, calls)):
        ax.text(v + 0.005, i, f"{v:.3f}  ({c} Jev calls)", va="center", color=INK, fontsize=9)
    ax.set_yticks(list(y), [POLICY_LABEL[p] for p in pol])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Hit@1 (frozen-policy replay on complete paired observations)")
    ax.set_title(f"{rid}: Hit@1 by routing policy", loc="left", color=INK)
    ax.grid(axis="y", visible=False)
    ax.annotate(SOURCE.format(rid=rid), (0, -0.25), xycoords="axes fraction", fontsize=7.5, color=INK2, va="top")
    files = _save(fig, out, f"{rid}_hit_by_policy", formats)
    plt.close(fig)
    return files


def budget_curve(curve: dict, out: Path, rid: str, formats=("png", "pdf", "svg")) -> list[str]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    b = curve["budgets"]
    for name, ys in curve["curves"].items():
        ax.plot(b, ys, color=CURVE_COLOR[name], linewidth=2, label=name)
    for label, val, style in (("Always-RAG", curve["always_rag"], ":"), ("Always-Jev", curve["always_jev"], "--"),
                              ("Two-action oracle (post hoc)", curve["oracle"], "-.")):
        ax.axhline(val, color=INK2, linewidth=1, linestyle=style)
        ax.text(b[0] + 8, val + 0.004, f"{label} {val:.3f}", fontsize=8, color=INK2)
    for B in (228, 392, 659):
        ax.axvline(B, color=GRID, linewidth=1)
    ax.set_xlabel("Matched budget: number of Jev calls (batch priority order)")
    ax.set_ylabel("Hit@1")
    ax.set_title(f"{rid}: matched-budget Hit@1 of frozen priority orders", loc="left", color=INK)
    ax.legend(frameon=False, loc="center right", fontsize=8)
    ax.annotate(SOURCE.format(rid=rid) + "\nVertical lines: preregistered H3 budgets 228 / 392 / 659.", (0, -0.24),
                xycoords="axes fraction", fontsize=7.5, color=INK2, va="top")
    files = _save(fig, out, f"{rid}_matched_budget_curve", formats)
    plt.close(fig)
    return files


def cost_quality(evaluation: dict, out: Path, rid: str, formats=("png", "pdf", "svg")) -> list[str]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    markers = {"ALWAYS_RAG": "o", "ALWAYS_JEV": "s", "AGREEMENT_GATE": "D", "MYOPIC_VOC": "^", "RISK_AWARE_VOC": "v"}
    for p, m in evaluation["metrics"].items():
        if p not in POLICY_LABEL:
            continue
        x, y = m["cost_usd_simulated_policy"], m["hit_at_1"]
        ax.scatter([x], [y], s=64, marker=markers[p], color=POLICY_COLOR[p], edgecolor="white", linewidth=2, zorder=3, label=POLICY_LABEL[p])
        ax.annotate(f"{POLICY_LABEL[p]}\n${x:.4f}, {y:.3f}", (x, y), xytext=(6, -4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Provider cost of the policy's Jev calls (USD, settled prices)")
    ax.set_ylabel("Hit@1")
    ax.set_title(f"{rid}: cost-quality of routing policies", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlim(left=-0.004, right=max(m["cost_usd_simulated_policy"] for m in evaluation["metrics"].values()) * 1.3 + 0.004)
    ax.annotate(SOURCE.format(rid=rid), (0, -0.2), xycoords="axes fraction", fontsize=7.5, color=INK2, va="top")
    files = _save(fig, out, f"{rid}_cost_quality", formats)
    plt.close(fig)
    return files


def repair_regression(matrix: dict, out: Path, rid: str, formats=("png", "pdf", "svg")) -> list[str]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    grid = [[matrix["both"], matrix["rag_only"]], [matrix["jev_only"], matrix["neither"]]]
    total = sum(sum(r) for r in grid)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(max(r) for r in grid) * 1.3)
    labels = [["both correct", "RAG only\n(regression)"], ["Jev only\n(repair)", "neither"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{grid[i][j]}\n{labels[i][j]}\n{grid[i][j] / total:.1%}", ha="center", va="center", fontsize=9,
                    color="white" if grid[i][j] > total * 0.3 else INK)
    ax.set_xticks([0, 1], ["Jev correct", "Jev wrong"])
    ax.set_yticks([0, 1], ["RAG correct", "RAG wrong"])
    ax.grid(False)
    ax.set_title(f"{rid}: repair-regression (Hit@1)", loc="left", color=INK)
    files = _save(fig, out, f"{rid}_repair_regression", formats)
    plt.close(fig)
    return files


def phase_counts(h: dict, out: Path, rid: str, formats=("png", "pdf", "svg")) -> list[str]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    a, by, b = h["phase_a_jev_calls"], h["phase_a_bypass"], h["phase_b_completion_calls"]
    ax.barh([1], [a], color="#2a78d6", height=0.5, edgecolor="white", linewidth=2, label="Phase A: Jev called (gate routed)")
    ax.barh([1], [by], left=[a], color="#c3c2b7", height=0.5, edgecolor="white", linewidth=2, label="Phase A: bypassed (RAG answer)")
    ax.barh([0], [b], color="#eb6834", height=0.5, edgecolor="white", linewidth=2, label="Phase B: counterfactual completion")
    ax.text(a / 2, 1, f"{a}", ha="center", va="center", color="white", fontsize=9)
    ax.text(a + by / 2, 1, f"{by}", ha="center", va="center", color=INK, fontsize=9)
    ax.text(b / 2, 0, f"{b}", ha="center", va="center", color="white", fontsize=9)
    ax.set_yticks([1, 0], ["Phase A (deployment)", "Phase B (research)"])
    ax.set_xlabel("Tasks / physical Jev requests")
    ax.set_title(f"{rid}: online Agreement Gate (Phase A) and completion (Phase B)", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3)
    ax.grid(axis="y", visible=False)
    files = _save(fig, out, f"{rid}_phase_counts", formats)
    plt.close(fig)
    return files


def generate_offline(result: dict, out_dir, formats=("png", "pdf", "svg")) -> dict:
    from .offline import headline, budget_curve as curve_data
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    fr = result["rounds"].get("FRESH_1000", {})
    if fr.get("evaluation"):
        h = headline(result)
        files += hit_by_policy(fr["evaluation"], out, "FRESH_1000", formats)
        files += cost_quality(fr["evaluation"], out, "FRESH_1000", formats)
        files += budget_curve(curve_data("FRESH_1000"), out, "FRESH_1000", formats)
        files += repair_regression(h["repair_regression_matrix"], out, "FRESH_1000", formats)
        files += phase_counts(h, out, "FRESH_1000", formats)
    fi = result["rounds"].get("FINAL_1000", {})
    if fi.get("evaluation"):
        files += hit_by_policy(fi["evaluation"], out, "FINAL_1000", formats)
    return {"directory": str(out), "files": files}


def export_tables(result: dict, out_dir) -> list[str]:
    """Export metrics and checks as CSV and JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for rid, r in result["rounds"].items():
        ev = r.get("evaluation")
        if not ev:
            continue
        path = out / f"{rid}_policy_metrics.csv"
        cols = ["policy", "n", "hit_at_1", "required_set_exact", "jev_calls", "invocation_rate", "cost_usd_simulated_policy",
                "latency_seconds_simulated_mean", "utility_mean", "utility_regret_vs_posthoc_oracle"]
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for p, m in ev["metrics"].items():
                w.writerow([p] + [m.get(c) for c in cols[1:]])
        written.append(path.name)
    checks = out / "reproduction_checks.csv"
    with checks.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "check", "status", "first_difference"])
        for rid, r in result["rounds"].items():
            for c in r["checks"]:
                w.writerow([rid, c["check"], c["status"], (c["differences"] or [""])[0]])
    written.append(checks.name)
    (out / "offline_reproduction.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    written.append("offline_reproduction.json")
    guard = mask_persisted([out / name for name in written])
    if guard["failed"]:
        raise RuntimeError("SECRET_GUARD_FAILED: " + "; ".join(guard["failed"]))
    return written
