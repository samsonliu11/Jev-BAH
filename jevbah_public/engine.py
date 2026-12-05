from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from . import RESEARCH_CORE, DATA_DIR, PAPER_MODEL, VERSION, ensure_core_on_path
from . import budget as B
from .paths import user_data_dir, writable_dir
from .secrets_store import RedactingClient, SecretStore, mask_persisted, redact, redact_deep, redact_registered_deep

ensure_core_on_path()

ROUND_KIND = {"CALIBRATION_600": "PAIRED_H0_H1", "FINAL_1000": "PAIRED_H0_H1", "FRESH_1000": "ONLINE_GATE_THEN_COMPLETION"}
CAL_MODEL = DATA_DIR / "models" / "CALIBRATION_600_calibrated_model.json"
LEDGER_SCHEMA = """
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE program_requests(
    key TEXT PRIMARY KEY,phase TEXT NOT NULL,run_binding TEXT NOT NULL,local_key TEXT NOT NULL,
    state TEXT NOT NULL,physical INTEGER NOT NULL,reserve_input INTEGER NOT NULL,
    reserve_output INTEGER NOT NULL,reserve_usd TEXT NOT NULL,input_tokens INTEGER,output_tokens INTEGER,
    usd TEXT,error TEXT,reserved_at TEXT NOT NULL,settled_at TEXT
);"""


class RunCancelled(Exception):
    """Run stopped by the user."""


class LimitReached(Exception):
    """Budget or time limit reached."""


@dataclass
class RunConfig:
    provider_mode: str = "FAKE"                    #fake | live
    experiment_mode: str = "PAPER_REPRODUCTION"    #paper_reproduction | custom
    round_id: str = "FRESH_1000"                   #calibration_600 | final_1000 | fresh_1000
    candidate_source: str = "SYNTHETIC"            #synthetic (fake only) | skillret_local
    custom_task_count: int | None = None           #custom: first n sealed fresh_1000 tasks
    custom_label: str = "custom"
    skillret_dir: str | None = None
    model_dir: str | None = None
    output_dir: str | None = None
    limits: B.BudgetLimits = field(default_factory=B.BudgetLimits)
    fake_failures: dict = field(default_factory=dict)   #fake only: {call_number: kind}
    confirmation: str = ""                         #live only: phrase shown by plan()
    model: str = PAPER_MODEL
    index_cache: bool = True                       #reuse verified corpus vectors

    def public_dict(self) -> dict:
        d = asdict(self)
        d.pop("confirmation", None)
        d["limits"] = self.limits.as_dict()
        return d


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_id(round_id: str, mode: str) -> str:
    return f"public-{mode.lower()}-{round_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.urandom(4).hex()}"


def rss_bytes() -> tuple[int | None, str]:
    """Resident memory in bytes."""
    try:
        status = Path("/proc/self/status")
        if status.exists():
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024, "current"
        if platform.system() == "Windows":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return int(pmc.WorkingSetSize), "current"
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (peak if platform.system() == "Darwin" else peak * 1024), "peak"
    except Exception:
        return None, "unavailable"


def tree_rss_bytes(pid: int | None = None) -> tuple[int | None, int]:
    """Resident memory of a process and all its descendants, and the process count."""
    pid = pid or os.getpid()
    try:
        import psutil
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
        return sum(p.memory_info().rss for p in procs), len(procs)
    except ImportError:
        pass
    except Exception:
        return None, 0
    if platform.system() == "Windows":
        return None, 0
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None, 0
    rows = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and all(x.isdigit() for x in parts):
            rows[int(parts[0])] = (int(parts[1]), int(parts[2]) * 1024)
    if pid not in rows:
        return None, 0
    tree, frontier = {pid}, [pid]
    while frontier:
        parent = frontier.pop()
        for child, (ppid, _) in rows.items():
            if ppid == parent and child not in tree:
                tree.add(child)
                frontier.append(child)
    return sum(rows[p][1] for p in tree), len(tree)


def ledger_costs(path, run_id: str) -> dict | None:
    """Settled, reserved and unknown cost of one run, read-only."""
    import sqlite3
    from contextlib import closing
    try:
        with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
            rows = db.execute("select state, usd, reserve_usd from program_requests where run_binding=?", (run_id,)).fetchall()
    except Exception:
        return None
    settled = sum((Decimal(u) for s, u, _ in rows if s == "done" and u is not None), Decimal(0))
    reserved = sum((Decimal(r) for s, _, r in rows if s == "reserved"), Decimal(0))
    unknown = sum((Decimal(u or r) for s, u, r in rows if s == "charged_unknown"), Decimal(0))
    return {"settled_usd": str(settled), "reserved_usd": str(reserved), "unknown_usd": str(unknown), "ledger_rows": len(rows)}


RESOURCE_PROBES: list = []   #extra samplers merged into resource events (remote gpu)

_PHASES = {"run_started": "run", "run_finished": "run", "resource": "resource", "ledger": "ledger",
           "rag_progress": "retrieval", "retrieval_progress": "retrieval", "error": "run"}
_STAGE_PHASE = {"A_ONLINE": "phase_a", "B_COMPLETION": "phase_b"}


def event_phase(body: dict) -> str:
    if body.get("phase"):
        return str(body["phase"])
    if body.get("event") in ("research_progress", "calibration_progress"):
        return _STAGE_PHASE.get(body.get("stage"), "paired")
    return _PHASES.get(body.get("event"), "run")


class EventStream:
    """Run event stream with resource samples and cancel checks."""

    def __init__(self, run_id: str, sink=None, *, log_path: Path | None = None, cancel: threading.Event | None = None,
                 dispatch_ceiling: int | None = None, deadline: float | None = None, paired: bool = False):
        self.run_id, self.sink, self.cancel = run_id, sink, cancel or threading.Event()
        self.seq = 0
        self.ceiling, self.deadline, self.paired = dispatch_ceiling, deadline, paired
        self._last_resource = 0.0
        self._cpu0 = (time.monotonic(), time.process_time())
        self._log = open(log_path, "a", encoding="utf-8") if log_path else None
        self._lock = threading.Lock()
        self.ledger_probe = None     #callable returning run costs, set once the ledger exists
        self.provider = None

    def _out(self, body: dict) -> None:
        with self._lock:
            self.seq += 1
            event = {"run_id": self.run_id, "seq": self.seq, "event_utc": utc(), "phase": event_phase(body)}
            event.update({k: v for k, v in body.items() if v is not None})
            if self._log:
                #redact string values only; keys, numbers and literals stay intact
                doc = redact_deep(json.loads(json.dumps(event, default=str)))
                self._log.write(json.dumps(doc, sort_keys=True) + "\n")
                self._log.flush()
        if self.sink:
            self.sink(event)

    def resource_sample(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_resource < 1.0:
            return
        cpu = time.process_time()
        rss, kind = rss_bytes()
        tree, procs = tree_rss_bytes()
        dt = max(1e-6, now - self._cpu0[0])
        body = {"event": "resource", "source": "local-runtime", "rss_bytes": rss, "rss_kind": kind, "rss_scope": "process",
                "tree_rss_bytes": tree, "tree_processes": procs, "cpu_seconds": cpu,
                "cpu_percent_interval_avg": 100 * (cpu - self._cpu0[1]) / dt}
        for probe in RESOURCE_PROBES:
            try:
                body.update(probe() or {})
            except Exception:  # noqa: BLE001
                pass
        self._out(body)
        if self.ledger_probe:
            costs = self.ledger_probe()
            if costs:
                self._out({"event": "ledger", "provider": self.provider, **costs})
        self._cpu0 = (now, cpu)
        self._last_resource = now

    def __call__(self, body: dict) -> None:
        self.resource_sample()
        self._out(body)
        if self.cancel.is_set():
            raise RunCancelled("stopped by user")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise LimitReached("TIME_LIMIT")
        if (self.paired and self.ceiling is not None and body.get("event") == "research_progress"
                and body.get("physical_requests", 0) >= self.ceiling and body.get("completed", 0) < body.get("total", 0)):
            raise LimitReached("REQUEST_LIMIT")

    def note(self, body: dict) -> None:
        self._out(body)

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None

    def reopen_log(self) -> None:
        with self._lock:
            if self._log:
                path = self._log.name
                self._log.close()
                self._log = open(path, "a", encoding="utf-8")


def secret_guard(stream: EventStream, run_dir: Path, ledger_path) -> dict:
    """Redact keys in the run files and ledger; the event log is reopened because it may be replaced."""
    try:
        report = mask_persisted([run_dir] + ([ledger_path] if ledger_path else []))
    except Exception as exc:  # noqa: BLE001
        report = {"files_checked": 0, "masked": [], "failed": [type(exc).__name__]}
    stream.reopen_log()
    return report


def create_local_ledger(folder: Path, binding: str):
    """Create the local programme ledger and return its class."""
    import sqlite3
    from jev_bah.controller.budget_guard import ProgrammeBudgetLedger
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = (folder / "programme.sqlite")
    anchor = path.with_suffix(".sqlite.anchor.json")
    if not path.exists():
        with path.open("xb"):
            pass
        os.chmod(path, 0o600)
        db = sqlite3.connect(path)
        try:
            db.executescript(LEDGER_SCHEMA)
            db.executemany("INSERT INTO metadata VALUES(?,?)", [("binding", binding), ("opening_spend_usd", "0")])
            db.commit()
        finally:
            db.close()
        st = path.stat()
        with anchor.open("x") as s:
            json.dump({"schema": "jev-bah-program-budget-anchor-1", "program_id": "jev-bah-programme-2026",
                       "ledger_instance_id": "jev-bah-programme-ledger-v1", "binding": binding, "opening_spend_usd": "0",
                       "sqlite_device": st.st_dev, "sqlite_inode": st.st_ino}, s)
        os.chmod(anchor, 0o600)
    resolved = path.resolve()

    class LocalLedger(ProgrammeBudgetLedger):
        CANONICAL_PATH = resolved

    return resolved, LocalLedger


def ledger_exposure(path: Path) -> Decimal | None:
    from jev_bah.runtime.ledger_adapter import read_programme_ledger
    if not Path(path).exists():
        return Decimal(0)
    return read_programme_ledger(path, allow_unanchored_test=True).exposure_exact


def live_ledger_dir() -> Path:
    return user_data_dir() / "ledger"


def load_protocol(cfg: RunConfig) -> dict:
    from . import protocols
    if cfg.experiment_mode == "CUSTOM":
        base = protocols.load("FRESH_1000")
        n = int(cfg.custom_task_count or 0)
        return protocols.custom_protocol(base, base["task_ids"][:n], label=cfg.custom_label)
    return protocols.load(cfg.round_id)


def plan(cfg: RunConfig, *, remote: bool = False) -> dict:
    """Run plan shown before starting; remote plans leave data, SDK and ledger checks to the server."""
    problems = []
    if cfg.provider_mode not in ("FAKE", "LIVE"):
        problems.append("PROVIDER_MODE_UNKNOWN")
    if cfg.experiment_mode not in ("PAPER_REPRODUCTION", "CUSTOM"):
        problems.append("EXPERIMENT_MODE_UNKNOWN")
    if cfg.experiment_mode == "CUSTOM" and not (cfg.custom_task_count and 1 <= cfg.custom_task_count <= 1000):
        problems.append("CUSTOM_TASK_COUNT_MUST_BE_1_TO_1000")
    if cfg.model != PAPER_MODEL:
        problems.append("MODEL_NOT_THE_PAPER_MODEL: only jev-1.14.0 is supported")
    if problems:
        return {"problems": problems}
    protocol = load_protocol(cfg)
    rid = protocol["round_id"]
    n = protocol["task_count"]
    hist = None
    try:
        s = json.loads((DATA_DIR / "frozen_records/RUN_SUMMARIES.json").read_text())["FRESH_1000"]
        hist = Decimal(s["settled_usd"]) / s["physical_requests"]
    except Exception:
        pass
    est = B.estimate(rid, n, historical_mean_usd=hist)
    ceiling, reasons = B.effective_ceiling(protocol["max_requests"], cfg.limits)
    out = {"round_id": rid, "experiment_mode": cfg.experiment_mode, "provider_mode": cfg.provider_mode, "kind": ROUND_KIND[rid],
           "task_count": n, "requests": est["requests"], "protocol_max_requests": protocol["max_requests"],
           "worst_case_usd": est["worst_case_usd"], "historical_mean_estimate_usd": est.get("historical_mean_estimate_usd"),
           "dispatch_ceiling": ceiling, "ceiling_reasons": reasons, "budget_terms": dict(B.BUDGET_TERMS), "price_note": B.PRICE_NOTE,
           "model": PAPER_MODEL, "protocol_sha256": protocol["protocol_sha256"], "problems": []}
    if cfg.provider_mode == "LIVE":
        lim_usd = cfg.limits.max_usd if cfg.limits.max_usd is not None else "?"
        out["confirmation_phrase"] = B.confirmation_phrase(rid if cfg.experiment_mode != "CUSTOM" else "CUSTOM", n, lim_usd)
        exposure = None if remote else ledger_exposure(live_ledger_dir() / "programme.sqlite")
        out["local_ledger_exposure_usd"] = str(exposure) if exposure is not None else "checked on the server"
        out["problems"] += B.check({"requests": est["requests"], "protocol_max_requests": protocol["max_requests"]}, cfg.limits,
                                   ledger_exposure_usd=exposure)
        if cfg.candidate_source != "SKILLRET_LOCAL":
            out["problems"].append("LIVE_REQUIRES_REAL_SKILLRET_CANDIDATES")
        from .fake_provider import sdk_available
        if not remote and not sdk_available():
            out["problems"].append("TYPESAFE_SDK_NOT_INSTALLED")
    if remote:
        out["execution"] = "REMOTE"
        out["note"] = "Dataset, model, SDK and ledger are checked on the server before the run starts."
    elif cfg.candidate_source == "SKILLRET_LOCAL":
        from .datasets import check_skillret, check_model
        sk = check_skillret(cfg.skillret_dir, protocol) if cfg.skillret_dir else {"ok": False, "detail": "not selected"}
        md = check_model(cfg.model_dir) if cfg.model_dir else {"ok": False, "detail": "not selected"}
        if not sk["ok"]:
            out["problems"].append("SKILLRET_DATA_NOT_VERIFIED: " + sk["detail"])
        if not md["ok"]:
            out["problems"].append("DENSE_MODEL_NOT_VERIFIED: " + md["detail"])
    if rid == "CALIBRATION_600" and cfg.candidate_source == "SKILLRET_LOCAL":
        out["note"] = "CALIBRATION_600 uses the SkillRet train split (data/queries/train.jsonl, data/skills/train.jsonl)."
    return out


def _gold_loader(skillret: Path, protocol: dict):
    def load():
        from jev_bah.common import checksum
        from jev_bah.retrieval.candidate_store import pilot_opaque_skill_id
        path = skillret / "data/queries" / f"{protocol['data_split']}.jsonl"
        if checksum(path) != protocol["input_hashes"]["queries_" + protocol["data_split"]]:
            raise ValueError("GOLD_SOURCE_CHANGED")
        ids = set(protocol["task_ids"])
        gold = {}
        with path.open() as f:
            for row in map(json.loads, f):
                if row["id"] in ids:
                    gold[row["id"]] = [pilot_opaque_skill_id(s) for s in row["skill_ids"]]
        return gold
    return load


_RUN_LOCK = threading.Lock()


def run(cfg: RunConfig, *, secrets: SecretStore | None = None, sink=None, cancel: threading.Event | None = None) -> dict:
    """Execute one run and return the public summary; one run at a time per process."""
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("RUN_ALREADY_ACTIVE")
    try:
        return _run(cfg, secrets=secrets, sink=sink, cancel=cancel)
    finally:
        _RUN_LOCK.release()


def _run(cfg: RunConfig, *, secrets: SecretStore | None, sink, cancel: threading.Event | None) -> dict:
    from jev_bah.common import digest
    from jev_bah.calibrated.pipeline import execute, ledger_for
    from jev_bah.calibrated.confirmation import execute_confirmation
    from jev_bah.calibrated import fake as frozen_fake
    from . import retrieval
    from jev_bah.retrieval.candidate_store import project_code_state

    p = plan(cfg)
    if p.get("problems"):
        raise ValueError("RUN_BLOCKED: " + "; ".join(p["problems"]))
    live = cfg.provider_mode == "LIVE"
    if live:
        if cfg.confirmation != p["confirmation_phrase"]:
            raise ValueError("LIVE_CONFIRMATION_PHRASE_MISMATCH")
        if not secrets or not secrets.is_set:
            raise ValueError("API_CREDENTIAL_MISSING")
    if cfg.candidate_source == "SYNTHETIC" and live:
        raise ValueError("MOCK_CANDIDATE_FORBIDDEN_IN_LIVE")
    if cfg.fake_failures and live:
        raise ValueError("FAILURE_INJECTION_IS_FAKE_ONLY")

    protocol = load_protocol(cfg)
    rid = protocol["round_id"]
    out_root = Path(cfg.output_dir).expanduser() if cfg.output_dir else None
    if out_root is None:
        from .paths import default_output_dir
        out_root = default_output_dir()
    ok, why = writable_dir(out_root)
    if not ok:
        raise ValueError("OUTPUT_DIR_NOT_WRITABLE: " + why)
    run_id = new_run_id(rid if cfg.experiment_mode != "CUSTOM" else "CUSTOM", cfg.provider_mode)
    run_dir = out_root / run_id
    run_dir.mkdir(mode=0o700, parents=True)
    start = time.monotonic()
    seconds = B.minutes_to_seconds(cfg.limits.max_minutes)
    stream = EventStream(run_id, sink, log_path=run_dir / "events.jsonl", cancel=cancel,
                         dispatch_ceiling=p["dispatch_ceiling"], deadline=start + seconds if seconds else None,
                         paired=ROUND_KIND[rid] == "PAIRED_H0_H1")
    evidence = "SYNTHETIC" if not live else "LIVE"
    header = {"schema": "jev-bah-public-run-1", "app_version": VERSION, "run_id": run_id, "round_id": rid, "config": cfg.public_dict(),
              "plan": {k: v for k, v in p.items() if k != "confirmation_phrase"}, "evidence_class": evidence,
              "started_utc": utc(), "paper_reproduction": cfg.experiment_mode == "PAPER_REPRODUCTION" and live,
              "note": "Provider: Fake (SYNTHETIC)" if not live else "Live Experiment (local run)"}
    (run_dir / "RUN_CONFIG.json").write_text(json.dumps(header, indent=2, sort_keys=True, default=str))
    stream.note({"event": "run_started", "round_id": rid, "kind": ROUND_KIND[rid], "task_count": protocol["task_count"],
                 "provider": cfg.provider_mode, "experiment_mode": cfg.experiment_mode, "model": PAPER_MODEL,
                 "request_cap": p["dispatch_ceiling"]})
    result: dict = {}
    error = None
    ledger_path = None
    try:
        #candidate pool: local retrieval
        if cfg.candidate_source == "SYNTHETIC":
            source = digest({"public_fake_source": run_id})
            candidates, truth = frozen_fake.candidates(protocol, source)
            gold_loader = lambda: truth  # noqa: E731
            stream.note({"event": "rag_progress", "phase": "complete", "state": "complete", "detail": "synthetic candidates"})
        else:
            source = project_code_state(RESEARCH_CORE)
            skillret, model_dir = Path(cfg.skillret_dir).expanduser().resolve(), Path(cfg.model_dir).expanduser().resolve()
            candidates = retrieval.build(protocol, skillret, model_dir, run_dir / "rag", stream, use_cache=cfg.index_cache)
            gold_loader = _gold_loader(skillret, protocol)
        manifest = {"source_state": source, "run_id": run_id, "round_id": rid, "experiment_mode": cfg.experiment_mode,
                    "provider_mode": cfg.provider_mode, "test_only": not live, "public_edition": VERSION}
        manifest["manifest_sha256"] = digest(manifest)
        #budget reservation ledger
        if live:
            path, cls = create_local_ledger(live_ledger_dir(), "LOCAL-LIVE")
        else:
            path, cls = create_local_ledger(run_dir / "fake_ledger", "LOCAL-FAKE")
        ledger_path = path
        ledger = ledger_for(path, protocol, writes=True, ledger_class=cls)
        stream.provider = cfg.provider_mode
        stream.ledger_probe = lambda: ledger_costs(path, run_id)
        model = json.loads(CAL_MODEL.read_text()) if rid in ("FINAL_1000", "FRESH_1000") else None
        if rid == "FRESH_1000" and model["model_sha256"] != protocol["calibration_model_sha256"]:
            raise ValueError("FRESH_CALIBRATION_MODEL_NOT_THE_PREREGISTERED_ONE")
        folder = run_dir / "execution"

        def go(provider):
            if rid == "FRESH_1000":
                recal = json.loads(Path(protocol["recalibrated_model_path"]).read_text())
                return execute_confirmation(protocol, candidates, manifest, ledger, provider, folder, gold_loader, model=model,
                                            recal=recal, fake=not live, emit=stream, max_dispatch=p["dispatch_ceiling"])
            return execute(protocol, candidates, manifest, ledger, provider, folder, gold_loader, model=model, fake=not live, emit=stream)

        if live:
            from jev_bah.provider.typesafe_direct import make_live_client, TypeSafeDirectProvider
            with make_live_client(secrets.reveal_for_client()) as client:
                result = go(TypeSafeDirectProvider(RedactingClient(client)))
        else:
            from .fake_provider import FakeProviderSession
            session = FakeProviderSession({int(k): v for k, v in cfg.fake_failures.items()})
            with session as provider:
                result = go(provider)
            result["fake_transport"] = session.transport
            result["fake_calls"] = session.calls
    except BaseException as exc:  # noqa: BLE001
        error = type(exc).__name__ + ": " + redact(str(exc))[:500]
        if not isinstance(exc, Exception):
            #interrupted: check the written files before leaving
            secret_guard(stream, run_dir, ledger_path)
            raise
    finally:
        stream.resource_sample(force=True)
        stream.ledger_probe = None
    status = result.get("status") or "FAILED_BEFORE_EXECUTION"
    frozen_error = (result.get("error") or "") + " " + (error or "")
    if "RunCancelled" in frozen_error:
        status = "CANCELLED_BY_USER"
    elif "LimitReached" in frozen_error or "FRESH_HARD_DISPATCH_CEILING" in frozen_error:
        status = "STOPPED_AT_USER_LIMIT"
    summary = {"schema": "jev-bah-public-run-summary-1", "run_id": run_id, "round_id": rid, "kind": ROUND_KIND[rid],
               "provider_mode": cfg.provider_mode, "experiment_mode": cfg.experiment_mode, "evidence_class": evidence,
               "status": status, "frozen_status": result.get("status"), "error": error or (redact(frozen_error.strip()) if frozen_error.strip() else None),
               "reconciled": result.get("reconciled"), "unknown_usd": result.get("unknown_usd"), "settled_usd": result.get("settled_usd"),
               "physical_requests": result.get("physical_requests"), "stage_a_physical_requests": result.get("stage_a_physical_requests"),
               "tasks_completed": result.get("tasks_completed"), "real_paid_requests": result.get("real_paid_requests"),
               "postprocess_error": result.get("postprocess_error"), "fake_transport": result.get("fake_transport"),
               "run_dir": str(run_dir), "finished_utc": utc(), "elapsed_seconds": round(time.monotonic() - start, 3),
               "receipt": {k: v for k, v in result.items() if k not in ("problems",)}}
    if not live:
        summary["warning"] = "SYNTHETIC: Fake Provider data"
    #key protection: a key left in any file fails the run
    summary["secret_guard"] = secret_guard(stream, run_dir, ledger_path)
    if summary["secret_guard"]["failed"]:
        summary["status"] = "SECRET_GUARD_FAILED"
    summary = redact_registered_deep(summary)
    (run_dir / "PUBLIC_RUN_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str))
    stream.note({"event": "run_finished", "status": summary["status"], "result": {k: summary[k] for k in (
        "status", "reconciled", "physical_requests", "stage_a_physical_requests", "tasks_completed", "unknown_usd", "settled_usd")}})
    stream.close()
    return summary
