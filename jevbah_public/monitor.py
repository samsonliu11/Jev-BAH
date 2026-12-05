from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation

from .budget import cost_rows

SUPPORTED_KINDS = ("PAIRED_H0_H1", "ONLINE_GATE_THEN_COMPLETION")
STAGE_LABELS = {"A_ONLINE": "Phase A (Agreement Gate)", "B_COMPLETION": "Phase B (Completion)",
                "PAIRED": "Paired H0/H1 acquisition"}
POLICIES = ("AGREEMENT_GATE", "MYOPIC_VOC", "RISK_AWARE_VOC")


@dataclass
class RunSpec:
    round_id: str
    task_count: int
    kind: str
    run_id: str
    model: str = "jev-1.14.0"
    request_cap: int = 0
    library: str = ""
    provider: str = "UNKNOWN"          #fake / live / offline
    experiment_mode: str = "PAPER_REPRODUCTION"


def _ts(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _is_zero(value) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return Decimal(str(value)) == 0
    except (InvalidOperation, ValueError):
        return False


@dataclass
class StageState:
    completed: int = 0
    total: int | None = None
    key: tuple | None = None
    accepted: int = 0
    stale: int = 0
    last: dict = field(default_factory=dict)
    physical_first: int | None = None
    physical_last: int | None = None


class MonitorModel:
    def __init__(self, spec: RunSpec | None = None, *, clock=time.time):
        self.clock = clock
        self.spec = spec
        self.status = "WAITING FOR EVENTS" if spec is None else "STARTING"
        self.stages: dict[str, StageState] = {}
        self.rag: dict[str, str] = {}
        self.retrieval: dict[str, dict] = {}
        self.digests: set[str] = set()
        self.seqs: set[tuple] = set()
        self.decisions = {p: {} for p in POLICIES}
        self.foreign_events = 0
        self.duplicate_events = 0
        self.resource: dict = {}
        self.replay = False   #replay of a recorded log
        self.errors: list[str] = []
        self.started = clock()
        self.first_event = None
        self.last_event = None
        self.final: dict | None = None
        self.final_problems: list[str] = []
        self.physical_requests = 0
        self.ledger: dict = {}
        self.retrieval_stale = 0
        self.max_usd = None

    #protocol binding
    def bind(self, spec: RunSpec):
        self.spec = spec
        if self.status == "WAITING FOR EVENTS":
            self.status = "STARTING"

    @property
    def binding_problem(self) -> str | None:
        if self.spec is None or not self.spec.run_id or not self.spec.task_count:
            return "PROTOCOL_NOT_BOUND"
        if self.spec.kind not in SUPPORTED_KINDS:
            return "PROTOCOL_KIND_UNSUPPORTED:" + str(self.spec.kind)
        return None

    @property
    def bound(self) -> bool:
        return self.binding_problem is None

    #event handling
    def apply(self, event: dict) -> None:
        kind = event.get("event")
        rid = event.get("run_id")
        if self.spec and self.spec.run_id and rid and rid != self.spec.run_id:
            self.foreign_events += 1
            return
        digest = json.dumps(event, sort_keys=True, default=str)
        seq = event.get("seq")
        ident = (rid, seq) if rid and isinstance(seq, int) and not isinstance(seq, bool) else None
        if digest in self.digests or (ident and ident in self.seqs):
            self.duplicate_events += 1
            return
        self.digests.add(digest)
        if ident:
            self.seqs.add(ident)
        stamp = _ts(event.get("last_event_utc") or event.get("event_utc"))
        if stamp is not None:
            self.first_event = stamp if self.first_event is None else min(self.first_event, stamp)
            self.last_event = stamp if self.last_event is None else max(self.last_event, stamp)
        if kind == "rag_progress":
            phase = event.get("phase")
            if phase:
                self.rag[phase] = event.get("state", "running")
            if self.status in ("STARTING", "WAITING FOR EVENTS"):
                self.status = "RUNNING (RAG)"
            return
        if kind == "retrieval_progress":
            stage = str(event.get("stage") or "")
            prev = self.retrieval.get(stage)
            order = event.get("seq") if isinstance(event.get("seq"), int) else None
            if prev and order is not None and prev.get("seq") is not None and order < prev["seq"]:
                self.retrieval_stale += 1
                return
            self.retrieval[stage] = {k: event.get(k) for k in ("state", "done", "total", "unit", "chunks_done", "chunks_total",
                                                                 "cache", "stage_detail", "tokenized", "seq")}
            if self.status in ("STARTING", "WAITING FOR EVENTS"):
                self.status = "RUNNING (RAG)"
            return
        if kind == "ledger":
            self.ledger.update({k: event[k] for k in ("settled_usd", "reserved_usd", "unknown_usd", "ledger_rows") if k in event})
            return
        if kind == "run_started":
            #first run event binds the monitor
            if self.spec is None and event.get("kind") and event.get("task_count"):
                self.bind(RunSpec(round_id=event.get("round_id", ""), task_count=int(event["task_count"]), kind=event["kind"],
                                  run_id=rid or "", model=event.get("model", "jev-1.14.0"), request_cap=int(event.get("request_cap") or 0),
                                  provider=event.get("provider", "UNKNOWN"), experiment_mode=event.get("experiment_mode", "PAPER_REPRODUCTION")))
            return
        if kind == "resource":
            self.resource = {k: v for k, v in event.items() if k not in ("event", "run_id", "seq")}
            return
        if kind == "error":
            self.errors.append(str(event.get("message", "error")))
            return
        if kind not in ("research_progress", "calibration_progress"):
            return
        stage = event.get("stage") or "PAIRED"
        st = self.stages.setdefault(stage, StageState())
        seq = event.get("seq")
        seq = seq if isinstance(seq, (int, float)) and not isinstance(seq, bool) else float("-inf")
        key = (int(event.get("completed") or 0), stamp if stamp is not None else float("-inf"), seq)
        for policy, decision in (event.get("routing") or {}).items():
            if policy in POLICIES and isinstance(decision, dict) and decision.get("route"):
                self.decisions[policy][event.get("task_id")] = decision["route"]
        phys = event.get("physical_requests")
        if isinstance(phys, int) and not isinstance(phys, bool):
            self.physical_requests = max(self.physical_requests, phys)
            st.physical_first = phys if st.physical_first is None else min(st.physical_first, phys)
            st.physical_last = phys if st.physical_last is None else max(st.physical_last, phys)
        if st.key is not None and key < st.key:
            st.stale += 1                       #stale for this phase
            return
        st.key = key
        st.accepted += 1
        st.completed = max(st.completed, int(event.get("completed") or 0))
        if event.get("total") is not None:
            st.total = int(event["total"])
        st.last = {k: v for k, v in event.items() if k != "routing"}
        for k in ("settled_usd", "unknown_usd", "input_tokens", "output_tokens"):
            if event.get(k) is not None:
                self.ledger[k] = event[k]
        if not self.final:
            self.status = "RUNNING " + STAGE_LABELS.get(stage, stage)

    #phase totals
    def phase_totals(self) -> dict:
        a = self.stages.get("A_ONLINE")
        b = self.stages.get("B_COMPLETION")
        gate = self.decisions["AGREEMENT_GATE"]
        jev_routes = sum(1 for r in gate.values() if r == "JEV")
        out = {"phase_a_decisions": a.completed if a else 0, "phase_a_jev_calls": jev_routes if a else None,
               "phase_a_bypass": (a.completed - jev_routes) if a else None,
               "phase_a_physical": (a.physical_last if a and a.physical_last is not None else None),
               "phase_b_calls": b.completed if b else (0 if a else None), "phase_b_total": b.total if b else None,
               "total_physical": self.physical_requests,
               "stale_events": sum(s.stale for s in self.stages.values()) + self.retrieval_stale,
               "duplicate_events": self.duplicate_events, "foreign_events": self.foreign_events}
        paired = self.stages.get("PAIRED")
        if paired:
            out.update({"paired_completed": paired.completed, "paired_total": paired.total})
        return out

    #final receipt
    def finish(self, result: dict) -> str:
        self.final = result
        problems = []
        status = result.get("status")
        fake = result.get("fake_provider")
        if status not in ("LIVE_COMPLETED", "TESTED_WITH_FAKE_PROVIDER"):
            problems.append("STATUS:" + str(status))
        if result.get("reconciled") is not True:
            problems.append("NOT_RECONCILED")
        if not _is_zero(result.get("unknown_usd")):
            problems.append("UNKNOWN_USD_NOT_ZERO_OR_MISSING")
        if result.get("error"):
            problems.append("EXECUTION_ERROR")
        if result.get("problems"):
            problems.append("RECEIPT_PROBLEMS")
        if status == "LIVE_COMPLETED" and (fake is not False or result.get("verified_execution") is not True):
            problems.append("LIVE_EXECUTION_NOT_VERIFIED")
        if status == "TESTED_WITH_FAKE_PROVIDER" and fake is not True:
            problems.append("PROVIDER_TYPE_MISMATCH")
        if status == "LIVE_COMPLETED" and result.get("real_paid_requests") != result.get("physical_requests"):
            problems.append("PAID_REQUEST_COUNT_MISMATCH")
        binding = self.binding_problem
        if binding:
            problems.append(binding)
        else:
            spec = self.spec
            if spec.run_id and result.get("run_id") != spec.run_id:
                problems.append("RUN_ID_MISMATCH")
            if result.get("round_id") != spec.round_id:
                problems.append("ROUND_MISMATCH")
            n = spec.task_count
            for name in ("tasks_completed", "physical_requests", "ledger_rows"):
                if result.get(name) != n:
                    problems.append(f"{name.upper()}_NOT_{n}")
            if spec.kind == "ONLINE_GATE_THEN_COMPLETION":
                if result.get("design") != "ONLINE_PRIMARY_THEN_COUNTERFACTUAL_COMPLETION":
                    problems.append("DESIGN_MISMATCH")
                stage_a = result.get("stage_a_physical_requests")
                if not isinstance(stage_a, int) or not 0 <= stage_a <= n:
                    problems.append("STAGE_A_PHYSICAL_MISSING")
                elif self.stages.get("A_ONLINE") and self.decisions["AGREEMENT_GATE"]:
                    routed = sum(1 for r in self.decisions["AGREEMENT_GATE"].values() if r == "JEV")
                    if routed != stage_a:
                        problems.append("STAGE_A_DISPATCH_NOT_EQUAL_ROUTES")
        self.final_problems = problems
        self.status = status if not problems else "UNKNOWN — RECONCILIATION REQUIRED"
        if result.get("postprocess_error"):
            self.status += " / POSTPROCESSING FAILED"
        return self.status


def memory_text(r: dict) -> str:
    """Process memory and process-tree memory, labelled separately."""
    rss, tree = r.get("rss_bytes"), r.get("tree_rss_bytes")
    own = f"{rss / 2**20:.0f} MiB ({r.get('rss_kind', '?')})" if isinstance(rss, (int, float)) else "n/a"
    whole = f"{tree / 2**20:.0f} MiB ({r.get('tree_processes')} processes)" if isinstance(tree, (int, float)) else "n/a"
    return f"Process Memory {own} | Process Tree Memory {whole}"


def gpu_text(g: dict) -> str:
    used, total = g.get("memory_used_mib"), g.get("memory_total_mib")
    return f"{g.get('index')}: {g.get('utilization_percent', '?')}% VRAM {used}/{total} MiB"


def retrieval_fraction(r: dict) -> float | None:
    """Completed share, or None when the stage has no countable total."""
    if r.get("state") == "complete":
        return 1.0
    done, total = r.get("done"), r.get("total")
    if r.get("stage_detail") == "tokenizing" or not isinstance(done, int) or not total:
        return None
    return min(1.0, done / total)


def retrieval_text(stage: str, r: dict) -> str:
    """One stage line with real counts; chunks are labelled as chunks."""
    done, total, unit = r.get("done"), r.get("total"), r.get("unit") or ""
    if r.get("stage_detail") == "tokenizing" and r.get("state") != "complete":
        core = f"tokenizing {r.get('tokenized')} / {total} skills"
    elif done is not None and total:
        core = f"{done} / {total} {unit}".rstrip()
    else:
        core = "complete" if r.get("state") == "complete" else "running"
    if r.get("chunks_total"):
        core += f" ({r.get('chunks_done')} / {r['chunks_total']} chunks)"
    if r.get("cache") and stage in ("Encoding Skills", "Building Dense Index", "Index"):
        core += f" [index {r['cache']}]"
    return f"{stage}: {core}"


def render_lines(model: MonitorModel, style, width: int = 100) -> list[str]:
    """Text lines for the CLI monitor panel."""
    from .terminal import pad
    s = model.spec
    t = model.phase_totals()
    lines = [style.paint("Live Monitor", "heading", bold=True)]
    state = "ok" if model.status in ("LIVE_COMPLETED", "TESTED_WITH_FAKE_PROVIDER") else "fail" if "UNKNOWN" in model.status or "FAIL" in model.status else "run"
    lines.append(f"{style.tag(state)} {model.status}")
    if s:
        lines.append(f"Experiment {s.run_id} | {s.round_id} | {s.experiment_mode} | provider {s.provider}")
        if s.provider == "FAKE":
            lines.append(style.paint("Provider: Fake (SYNTHETIC: simulated responses, no paid requests)", "warn", bold=True))
    else:
        lines.append(style.paint("Protocol NOT BOUND", "fail"))
    if model.retrieval:
        for stage, r in model.retrieval.items():
            if stage != "Index":
                lines.append("  " + retrieval_text(stage, r))
    else:
        lines.append("RAG: " + ", ".join(f"{k}={v}" for k, v in model.rag.items()) if model.rag else "RAG: waiting")
    n = s.task_count if s else 0
    bar_w = max(10, min(40, width - 40))
    a = model.stages.get("A_ONLINE")
    if a or (s and s.kind == "ONLINE_GATE_THEN_COMPLETION"):
        done = a.completed if a else 0
        lines.append(pad("Phase A", 24) + f"{style.bar(done / n if n else 0, bar_w)} {done}/{n}")
        lines.append(f"   Jev calls {t['phase_a_jev_calls'] if t['phase_a_jev_calls'] is not None else 'n/a'} | RAG bypass {t['phase_a_bypass'] if t['phase_a_bypass'] is not None else 'n/a'}")
        b = model.stages.get("B_COMPLETION")
        btotal = b.total if b and b.total else (t["phase_a_bypass"] or 0)
        bdone = b.completed if b else 0
        lines.append(pad("Phase B", 24) + f"{style.bar(bdone / btotal if btotal else 0, bar_w)} {bdone}/{btotal if btotal else 'n/a'}")
    p = model.stages.get("PAIRED")
    if p:
        lines.append(pad("Paired H0/H1", 24) + f"{style.bar(p.completed / n if n else 0, bar_w)} {p.completed}/{n}")
    lines.append(f"Request Count {t['total_physical']}" + (f" / limit {s.request_cap}" if s and s.request_cap else ""))
    last = (a.last if a else {}) | (model.stages.get('B_COMPLETION').last if model.stages.get('B_COMPLETION') else {})
    elapsed = "— (replay)" if getattr(model, "replay", False) else f"{time.time() - model.started:6.1f} s"
    lines.append(f"Elapsed {elapsed} | events stale {t['stale_events']} dup {t['duplicate_events']} foreign {t['foreign_events']}")
    if model.resource:
        r = model.resource
        cpu = r.get("cpu_percent_interval_avg", r.get("cpu_percent"))
        cpu_txt = f"CPU {cpu:.0f}% (this process)" if isinstance(cpu, (int, float)) else "CPU n/a"
        lines.append(cpu_txt + " | " + memory_text(r))
        if r.get("gpus"):
            lines.append("GPU " + "; ".join(gpu_text(g) for g in r["gpus"]))
    provider = s.provider if s else None
    if provider in ("FAKE", "LIVE"):
        lines.append(" | ".join(f"{k} {v}" for k, v in cost_rows(provider, settled=model.ledger.get("settled_usd"),
                                                                   reserved=model.ledger.get("reserved_usd"),
                                                                   unknown=model.ledger.get("unknown_usd"),
                                                                   max_usd=getattr(model, "max_usd", None))))
    if model.final_problems:
        lines.append(style.tag("fail") + " Receipt problems: " + ", ".join(model.final_problems))
    if model.errors:
        lines.append(style.tag("fail") + " Errors: " + "; ".join(model.errors[-3:]))
    if last.get("task_id"):
        lines.append(style.paint("Last task " + str(last.get("task_id")), "muted"))
    return lines
