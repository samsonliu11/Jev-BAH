"""Server-side job commands; run from the deployed release and print JSON."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from collections import deque
from pathlib import Path

MARKER = ".jevbah-public-root"
JOB_ID = re.compile(r"[a-z0-9][a-z0-9-]{7,63}")
RUN_ID = re.compile(r"public-[A-Za-z0-9_.-]{1,120}")
EVENT_CHUNK = 512 * 1024
AGENT_TAG = "jevbah_public.remote.agent"
PROTO = "@jevbah "             #prefix of protocol lines; any other output is diagnostics
HEARTBEAT = 2.0
STALE = 30.0                   #seconds without a heartbeat before the outcome is open
HANDSHAKE = 20.0               #detached start waits this long for the worker to enter
STOP_GRACE = 60.0              #a stop during initialisation ends the worker after this long
REQUEST_LIMIT = 256 * 1024
LOG_LIMIT = 2 * 2**20
OK_STATUSES = ("TESTED_WITH_FAKE_PROVIDER", "LIVE_COMPLETED")
STOP_STATUSES = ("CANCELLED_BY_USER", "STOPPED_AT_USER_LIMIT")
REQUIRED_RESULTS = ("PUBLIC_RUN_SUMMARY.json", "RUN_CONFIG.json", "events.jsonl")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "RAYON_NUM_THREADS")


def out(**body) -> None:
    print(json.dumps(body, default=str), flush=True)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def fail(code: str):
    out(ok=False, error=code)
    raise SystemExit(2)


def root_dir(value: str) -> Path:
    root = Path(value).expanduser().resolve()
    if not (root / MARKER).is_file():
        fail("REMOTE_DIR_NOT_OURS")
    return root


def job_dir(root: Path, job: str) -> Path:
    if not JOB_ID.fullmatch(job or ""):
        fail("JOB_ID_INVALID")
    return root / "jobs" / job


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def write_json(path: Path, value) -> None:
    """Atomic, durable replace."""
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(value, indent=1, default=str))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def identity() -> dict:
    """This process as seen from its own pid namespace; pids never identify a process across sessions."""
    me = {"pid": os.getpid(), "host": os.uname().nodename}
    try:
        me["pid_namespace"] = os.readlink("/proc/self/ns/pid")
        me["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        me["start_ticks"] = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    except OSError:
        pass
    return me


def mark(job: Path, name: str, **extra) -> None:
    """Append one startup milestone; written and synced at once so it survives an abrupt end."""
    line = json.dumps({"milestone": name, "utc": utc(), "epoch": time.time(), **extra}, default=str) + "\n"
    fd = os.open(job / "milestones.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line.encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def milestones(job: Path) -> list[dict]:
    try:
        rows = (job / "milestones.jsonl").read_text().splitlines()[-200:]
    except OSError:
        return []
    out_rows = []
    for r in rows:
        try:
            out_rows.append(json.loads(r))
        except ValueError:
            continue
    return out_rows


def run_dir(job: Path) -> Path | None:
    runs = sorted(p for p in (job / "out").glob("public-*") if p.is_dir()) if (job / "out").is_dir() else []
    return runs[-1] if runs else None


def stop_valid(job: Path, request: dict) -> bool:
    """A stop request counts only for this job and with this job's token."""
    stop = read_json(job / "stop.request")
    return bool(stop and stop.get("job_id") == job.name and request.get("stop_token_sha256")
                and stop.get("token_sha256") == request["stop_token_sha256"])


#gpu samples for resource events
def gpu_probe(ids: str | None):
    smi = shutil.which("nvidia-smi")
    state = {"t": 0.0, "last": None}
    if not smi:
        return None

    def probe():
        if time.monotonic() - state["t"] < 5:
            return state["last"]
        state["t"] = time.monotonic()
        argv = [smi, "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]
        if ids:
            argv.insert(1, f"--id={ids}")
        try:
            text = subprocess.run(argv, capture_output=True, text=True, timeout=5).stdout
            gpus = []
            for line in text.strip().splitlines():
                i, u, used, total = [x.strip() for x in line.split(",")]
                gpus.append({"index": int(i), "utilization_percent": int(float(u)), "memory_used_mib": int(float(used)),
                             "memory_total_mib": int(float(total))})
            state["last"] = {"gpus": gpus}
        except Exception:
            state["last"] = None
        return state["last"]

    return probe


def worker_env(root: Path, request: dict) -> dict:
    """Environment of the worker process; thread limits apply before any library starts."""
    env = dict(os.environ)
    threads = str(int(request.get("cpu_threads") or 1))
    for name in THREAD_VARS:
        env[name] = threads
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["JEVBAH_HOME"] = str(root / "home")
    gpu = request.get("gpu_id")
    env["CUDA_VISIBLE_DEVICES"] = str(gpu) if gpu is not None and request.get("device") == "cuda" else ""
    live_env = request.get("credential_mode") == "server_env" and (request.get("config") or {}).get("provider_mode") == "LIVE"
    for name in list(env):
        #credentials reach the worker only for a live run using the server variable
        sensitive = name.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_KEY")) or name == request.get("server_env_var")
        if sensitive and not (live_env and name == request.get("server_env_var")):
            env.pop(name)
    return env


class StopBeforeEngine(Exception):
    pass


def worker(root: Path, job: Path) -> int:
    """The run itself; started by the supervisor, never detached on its own."""
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    mark(job, "WORKER_ENTERED", **identity())

    def step(name, **extra):
        mark(job, name, **extra)
        if stopping.is_set():
            raise StopBeforeEngine(name)
    request = read_json(job / "job.json") or {}
    secret = sys.stdin.readline(4096).strip() or None
    result: dict = {"state": "failed", "status": "FAILED_BEFORE_ENGINE"}
    code = 3
    try:
        threads = int(request.get("cpu_threads") or 1)
        for name in THREAD_VARS:
            os.environ[name] = str(threads)
        os.environ["JEVBAH_HOME"] = str(root / "home")
        step("ENVIRONMENT_READY", cpu_threads=threads, device=request.get("device"))
        import faulthandler
        faulthandler.enable()
        from .. import engine
        from .. import budget as B
        from ..secrets_store import SecretStore, install_global_redaction
        install_global_redaction()
        try:
            import torch
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(threads)
        except Exception:
            pass
        step("DEPENDENCIES_LOADED")
        probe = gpu_probe(os.environ.get("CUDA_VISIBLE_DEVICES") or None)
        if probe and request.get("device") == "cuda":
            engine.RESOURCE_PROBES.append(probe)
        c = dict(request["config"])
        limits = B.BudgetLimits(**c.pop("limits", {}))
        cfg = engine.RunConfig(**c, limits=limits)
        cfg.output_dir = str(job / "out")
        store = SecretStore()
        mode = request.get("credential_mode", "none")
        if mode == "session_key" and secret and cfg.provider_mode == "LIVE":
            store.set(secret, "remote-session")
        elif mode == "server_env" and cfg.provider_mode == "LIVE":
            store.load_environment(request.get("server_env_var") or "TYPESAFE_API_KEY")
        secret = None
        if cfg.provider_mode == "LIVE" and not store.is_set:
            result = {"state": "failed", "status": "CREDENTIAL_INJECTION_FAILED"}
            return code
        step("CONFIG_VALIDATED", provider=cfg.provider_mode, candidates=cfg.candidate_source)
        seen = {"run": False}

        def sink(event):
            if not seen["run"] and event.get("event") == "run_started":
                seen["run"] = True
                mark(job, "EXPERIMENT_RUNNING", run_id=event.get("run_id"))
        mark(job, "ENGINE_STARTED")
        summary = engine.run(cfg, secrets=store, sink=sink, cancel=stopping)
        store.clear()
        result = {"state": "completed", "status": summary["status"], "run_id": summary["run_id"],
                  "reconciled": summary.get("reconciled"), "real_paid_requests": summary.get("real_paid_requests"),
                  "error": summary.get("error")}
        code = 0
    except StopBeforeEngine as exc:
        result, code = {"state": "stopped", "status": "STOPPED_BEFORE_ENGINE", "detail": f"stopped after {exc}"}, 4
    except BaseException as exc:  # noqa: BLE001
        try:
            from ..secrets_store import redact
        except BaseException:  # noqa: BLE001
            redact = lambda t: "[traceback withheld: redaction unavailable]"  # noqa: E731
        tb = redact("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        result = {"state": "failed", "status": "FAILED", "error_type": type(exc).__name__, "error": redact(str(exc))[:500],
                  "traceback": tb[-4000:]}
        code = 3
    finally:
        secret = None
        result["finished_utc"] = utc()
        write_json(job / "result.json", result)
    return code


class Supervisor:
    """Starts the worker as its own child, keeps a heartbeat and writes the exit record."""

    def __init__(self, root: Path, job: Path, request: dict, secret: str | None, emit=None):
        self.root, self.job, self.request = root, job, request
        self.secret = secret
        self.emit = emit or (lambda body: None)
        self.stop_event = threading.Event()
        self.stop_reason: str | None = None
        self.tail: deque = deque(maxlen=40)
        self.log_bytes = 0
        self.log_dropped = 0

    def request_stop(self, reason: str) -> None:
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()

    def _pump(self, stream) -> None:
        """Copy worker output to worker.log (bounded); keeps a short tail for the exit record."""
        secret = self.secret
        with open(self.job / "worker.log", "ab", buffering=0) as log:
            for raw in iter(lambda: stream.readline(65536), b""):
                if secret:
                    raw = raw.replace(secret.encode(), b"[REDACTED]")
                if self.log_bytes + len(raw) <= LOG_LIMIT:
                    log.write(raw)
                    self.log_bytes += len(raw)
                else:
                    self.log_dropped += len(raw)
                self.tail.append(raw.decode("utf-8", "replace").rstrip()[:300])

    def _status(self, state: str, child_pid: int | None) -> None:
        ms = milestones(self.job)
        body = {"job_id": self.job.name, "state": state, "heartbeat_utc": utc(), "heartbeat_epoch": time.time(),
                "process_mode": self.request.get("process_mode"), "supervisor": self.me, "worker_pid": child_pid,
                "last_milestone": ms[-1]["milestone"] if ms else None, "stop_requested": self.stop_event.is_set(),
                "stop_reason": self.stop_reason}
        write_json(self.job / "status.json", body)
        self.emit({"type": "heartbeat", **{k: body[k] for k in ("state", "heartbeat_utc", "last_milestone", "stop_requested")}})

    def run(self) -> dict:
        self.me = identity()
        mark(self.job, "SUPERVISOR_STARTED", **self.me)
        argv = [sys.executable, "-B", "-E", "-s", "-u", "-m", AGENT_TAG, "worker", "--root", str(self.root), "--job", self.job.name]
        child = subprocess.Popen(argv, cwd=str(self.root / "current"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, env=worker_env(self.root, self.request), close_fds=True)
        try:
            child.stdin.write(((self.secret or "") + "\n").encode())
            child.stdin.close()
        except OSError:
            pass
        pump = threading.Thread(target=self._pump, args=(child.stdout,), daemon=True)
        pump.start()
        sent, last_hb, stop_at, killed = 0, 0.0, None, False
        state = "STARTING"
        while True:
            rc = child.poll()
            ms = milestones(self.job)
            for m in ms[sent:]:
                self.emit({"type": "milestone", "name": m.get("milestone"), "utc": m.get("utc")})
            sent = len(ms)
            names = [m.get("milestone") for m in ms]
            if rc is not None:
                break
            if not self.stop_event.is_set() and stop_valid(self.job, self.request):
                self.request_stop("STOP_REQUESTED_BY_USER")
            if self.stop_event.is_set() and stop_at is None:
                stop_at = time.monotonic()
                child.send_signal(signal.SIGTERM)     #own child only
                state = "STOPPING"
                self.emit({"type": "stopping", "reason": self.stop_reason})
            if (stop_at is not None and not killed and "ENGINE_STARTED" not in names
                    and time.monotonic() - stop_at > STOP_GRACE):
                child.kill()                          #still initialising: nothing was dispatched yet
                killed = True
            if state != "STOPPING":
                state = "RUNNING" if "ENGINE_STARTED" in names else "STARTING"
            if time.monotonic() - last_hb >= HEARTBEAT:
                self._status(state, child.pid)
                last_hb = time.monotonic()
            time.sleep(0.25)
        pump.join(timeout=10)
        rec = self.exit_record(rc, names, killed)
        self._status(rec["state"], None)
        write_json(self.job / "exit.json", rec)
        self.emit({"type": "exit", **rec})
        self.secret = None
        return rec

    def exit_record(self, rc: int, names: list, killed: bool) -> dict:
        res = read_json(self.job / "result.json")
        rd = run_dir(self.job)
        rec = {"job_id": self.job.name, "returncode": rc if rc >= 0 else None, "signal": -rc if rc < 0 else None,
               "stop_requested": self.stop_event.is_set(), "stop_reason": self.stop_reason,
               "last_milestone": names[-1] if names else None, "finished_utc": utc(), "run_id": rd.name if rd else None,
               "log_tail": [t for t in self.tail if t][-12:], "log_bytes_dropped": self.log_dropped}
        if res:
            rec.update({k: res.get(k) for k in ("status", "error_type", "error", "traceback", "reconciled", "real_paid_requests")})
            rec["run_id"] = res.get("run_id") or rec["run_id"]
            status = res.get("status")
            if res.get("state") == "completed" and status in OK_STATUSES:
                missing = [n for n in REQUIRED_RESULTS if not (rd and (rd / n).is_file())]
                rec["state"] = "FAILED" if missing else "COMPLETED"
                if missing:
                    rec.update(status="RESULT_ARTIFACTS_MISSING", detail="missing: " + ", ".join(missing))
            elif res.get("state") == "stopped" or status in STOP_STATUSES:
                rec["state"] = "STOPPED"
            else:
                rec["state"] = "FAILED"
        elif rc < 0:
            try:
                name = signal.Signals(-rc).name
            except ValueError:
                name = str(-rc)
            #only the signals this supervisor sent count as a stop
            stopped = killed or (self.stop_event.is_set() and -rc == signal.SIGTERM)
            rec["state"] = "STOPPED" if stopped else "FAILED"
            rec["status"] = "STOPPED_DURING_INITIALIZATION" if stopped else "WORKER_ENDED_BY_SIGNAL"
            rec["detail"] = f"worker ended by signal {name} before writing a result"
        else:
            rec.update(state="FAILED", status="WORKER_EXITED_WITHOUT_RESULT",
                       detail=f"worker exited with code {rc} before writing a result")
        return rec


def accept(root: Path, request: dict) -> tuple[Path, dict]:
    """Create the job folder exactly once; a repeated id is refused, so a run is never dispatched twice."""
    job = job_dir(root, request.get("job_id", ""))
    try:
        job.mkdir(mode=0o700)
    except FileExistsError:
        fail("JOB_ALREADY_EXISTS")
    token = request.pop("stop_token", None)
    body = {**request, "created_utc": utc(), "stop_token_sha256": sha256_text(token) if token else None}
    body.pop("session_key", None)
    write_json(job / "job.json", body)
    mark(job, "JOB_CREATED", process_mode=request.get("process_mode"))
    return job, body


def read_request(stream) -> tuple[dict, str | None]:
    line = stream.readline(REQUEST_LIMIT)
    try:
        request = json.loads(line)
    except ValueError:
        fail("REQUEST_INVALID")
    if not isinstance(request, dict):
        fail("REQUEST_INVALID")
    return request, request.pop("session_key", None)


def cmd_run(a) -> None:
    """Persistent SSH: the run lives in this session; protocol lines on stdout, control lines on stdin."""
    root = root_dir(a.root)
    stdin = sys.stdin.buffer
    request, secret = read_request(stdin)
    request["process_mode"] = "persistent_ssh"
    job, request = accept(root, request)
    lock = threading.Lock()
    alive = {"out": True}

    def emit(body):
        if not alive["out"]:
            return
        try:
            with lock:
                sys.stdout.write(PROTO + json.dumps(body, default=str) + "\n")
                sys.stdout.flush()
        except (BrokenPipeError, OSError):
            alive["out"] = False
            sup.request_stop("CONTROLLER_DISCONNECTED")

    sup = Supervisor(root, job, request, secret, emit)
    secret = None
    expected = request.get("stop_token_sha256")

    def control():
        for raw in iter(lambda: stdin.readline(4096), b""):
            parts = raw.decode("utf-8", "replace").split()
            if len(parts) == 2 and parts[0] == "stop" and expected and sha256_text(parts[1]) == expected:
                sup.request_stop("STOP_REQUESTED_BY_USER")
        #the controlling connection closed its side: this run ends with it
        sup.request_stop("CONTROLLER_DISCONNECTED")

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, lambda *_: sup.request_stop("SUPERVISOR_SIGNALLED"))
    emit({"type": "accepted", "job_id": job.name, "identity": identity()})
    threading.Thread(target=control, daemon=True).start()
    rec = sup.run()
    try:
        sys.stdout.flush()
    except OSError:
        pass
    #the control thread may still wait on stdin: leave without interpreter shutdown
    os._exit(0 if rec.get("state") == "COMPLETED" else 1)


def detach(root: Path, job: Path, request: dict, secret: str | None) -> dict:
    """Detached mode: returns once the worker entered or the handshake timed out."""
    r, w = os.pipe()
    pid = os.fork()
    if pid:
        os.close(w)
        with os.fdopen(r) as f:
            ready = f.read()
        os.waitpid(pid, 0)
        t0 = time.monotonic()
        while time.monotonic() - t0 < HANDSHAKE:
            names = [m.get("milestone") for m in milestones(job)]
            if "WORKER_ENTERED" in names or (job / "exit.json").exists():
                break
            time.sleep(0.2)
        names = [m.get("milestone") for m in milestones(job)]
        return {"supervisor_ready": ready == "ok", "worker_entered": "WORKER_ENTERED" in names,
                "exit_recorded": (job / "exit.json").exists()}
    os.close(r)
    os.setsid()
    if os.fork():
        os._exit(0)
    os.setpgid(0, 0)
    log = os.open(job / "supervisor.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    null = os.open(os.devnull, os.O_RDONLY)
    for fd, target in ((0, null), (1, log), (2, log)):
        os.dup2(target, fd)
    code = 0
    try:
        sup = Supervisor(root, job, request, secret)
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, lambda *_: sup.request_stop("SUPERVISOR_SIGNALLED"))
        os.write(w, b"ok")
        os.close(w)
        sup.run()
    except BaseException:  # noqa: BLE001
        code = 1
        traceback.print_exc()
    finally:
        os._exit(code)


def slurm_script(root: Path, job: Path, req: dict) -> str:
    s = req.get("slurm") or {}
    lines = ["#!/bin/sh", f"#SBATCH --job-name=jevbah-{job.name[:16]}", f"#SBATCH --output={job}/slurm-%j.log",
             f"#SBATCH --cpus-per-task={int(req.get('cpu_threads') or 1)}", f"#SBATCH --time={s['time_limit']}"]
    for key, flag in (("partition", "--partition"), ("account", "--account"), ("memory", "--mem")):
        if s.get(key):
            lines.append(f"#SBATCH {flag}={s[key]}")
    if int(s.get("gpus") or 0) > 0:
        lines.append(f"#SBATCH --gpus={int(s['gpus'])}")
    q = shlex.quote
    lines.append(f"cd {q(str(root / 'current'))} && exec {q(sys.executable)} -B -E -s -m {AGENT_TAG} supervise --root {q(str(root))} "
                 f"--job {q(job.name)}")
    return "\n".join(lines) + "\n"


def cmd_start(a) -> None:
    """Detached or SLURM submission."""
    root = root_dir(a.root)
    request, secret = read_request(sys.stdin.buffer)
    mode = request.setdefault("process_mode", "slurm" if request.get("scheduler") == "slurm" else "detached")
    if mode not in ("detached", "slurm"):
        fail("PROCESS_MODE_NOT_DETACHED_OR_SLURM")
    if mode == "slurm" and secret:
        fail("SLURM_SESSION_KEY_UNSUPPORTED")
    job, request = accept(root, request)
    if mode == "slurm":
        (job / "run.sbatch").write_text(slurm_script(root, job, request))
        r = subprocess.run(["sbatch", "--parsable", str(job / "run.sbatch")], capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            write_json(job / "exit.json", {"state": "FAILED", "status": "SLURM_SUBMIT_FAILED", "finished_utc": utc(),
                                           "detail": r.stderr.strip()[:200]})
            return out(ok=False, error="SLURM_SUBMIT_FAILED", job_id=job.name, detail=r.stderr.strip()[:200])
        slurm_id = r.stdout.strip().split(";")[0]
        write_json(job / "slurm.json", {"slurm_job_id": slurm_id, "submitted_utc": utc()})
        return out(ok=True, job_id=job.name, slurm_job_id=slurm_id, state="SUBMITTED")
    hs = detach(root, job, request, secret)
    secret = None
    out(ok=True, job_id=job.name, state="STARTING" if hs["worker_entered"] else "SUBMITTED", handshake=hs)


def cmd_supervise(a) -> None:
    """Foreground supervisor for a job created earlier (SLURM batch step)."""
    root = root_dir(a.root)
    job = job_dir(root, a.job)
    request = read_json(job / "job.json") or {}
    if (job / "exit.json").exists() or (job / "status.json").exists():
        fail("JOB_ALREADY_STARTED")
    sup = Supervisor(root, job, request, None)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, lambda *_: sup.request_stop("SUPERVISOR_SIGNALLED"))
    sup.run()


def cmd_worker(a) -> None:
    root = root_dir(a.root)
    raise SystemExit(worker(root, job_dir(root, a.job)))


def _legacy_exit(ex: dict) -> dict:
    """rc4 exit records used lower-case states."""
    s = str(ex.get("state") or "").upper()
    return {**ex, "state": s if s in ("COMPLETED", "FAILED", "STOPPED") else "UNKNOWN"}


def state_of(job: Path, now: float | None = None) -> dict:
    """Job state from the server's records; heartbeats decide liveness, never a pid from another session."""
    now = time.time() if now is None else now
    if not job.is_dir():
        return {"job_id": job.name, "state": "UNKNOWN", "found": False, "detail": "job not found on server"}
    ex, st, req = read_json(job / "exit.json"), read_json(job / "status.json"), read_json(job / "job.json") or {}
    ms = milestones(job)
    rd = run_dir(job)
    body = {"job_id": job.name, "found": True, "run_id": rd.name if rd else None,
            "stop_requested": (job / "stop.request").exists() or (job / "STOP_REQUESTED.json").exists(),
            "milestones": [m.get("milestone") for m in ms][-20:], "process_mode": req.get("process_mode") or "legacy-detached"}
    if ex:
        return {**body, **_legacy_exit(ex)}
    slurm = read_json(job / "slurm.json")
    if slurm and not st:
        try:
            r = subprocess.run(["squeue", "-h", "-j", slurm["slurm_job_id"], "-o", "%T"], capture_output=True, text=True, timeout=30)
            q = r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            q = ""
        if q:
            return {**body, "state": "SUBMITTED" if q == "PENDING" else "STARTING", "scheduler_state": q, **slurm}
    if st and isinstance(st.get("heartbeat_epoch"), (int, float)):
        age = now - st["heartbeat_epoch"]
        if age <= STALE:
            return {**body, "state": st.get("state") or "STARTING", "heartbeat_age": round(age, 1),
                    "last_milestone": st.get("last_milestone")}
        return {**body, "state": "UNKNOWN", "heartbeat_age": round(age, 1), "last_milestone": st.get("last_milestone"),
                "detail": f"no heartbeat for {age:.0f} s and no exit record: the process ended without writing one "
                          "(session closed, killed or host failure)"}
    if (job / "pid.json").exists():
        return {**body, "state": "UNKNOWN", "detail": "rc4 detached job: process ended without an exit record"}
    created = (job / "job.json").stat().st_mtime if (job / "job.json").exists() else 0
    if now - created <= STALE:
        return {**body, "state": "SUBMITTED"}
    return {**body, "state": "UNKNOWN", "detail": "the worker never reported"}


def cmd_status(a) -> None:
    root = root_dir(a.root)
    out(ok=True, **state_of(job_dir(root, a.job)))


def cmd_sync(a) -> None:
    root = root_dir(a.root)
    job = job_dir(root, a.job)
    st = state_of(job)
    rd = run_dir(job)
    data, offset, oversize = b"", a.offset, None
    if rd and (rd / "events.jsonl").is_file():
        with open(rd / "events.jsonl", "rb") as f:
            f.seek(a.offset)
            raw = f.read(EVENT_CHUNK)
            cut = raw.rfind(b"\n") + 1
            if cut == 0 and len(raw) == EVENT_CHUNK:
                #one line longer than a chunk: skip to its end and report it
                skipped = len(raw)
                while True:
                    more = f.read(EVENT_CHUNK)
                    nl = more.find(b"\n")
                    if nl >= 0 or not more:
                        skipped += (nl + 1) if nl >= 0 else len(more)
                        break
                    skipped += len(more)
                oversize = {"offset": a.offset, "bytes": skipped}
                offset = a.offset + skipped
            else:
                data, offset = raw[:cut], a.offset + cut
    out(ok=True, job_id=job.name, status=st, events=data.decode("utf-8", errors="replace"), offset=offset,
        more=bool(oversize) or (bool(data) and len(data) >= EVENT_CHUNK - 4096), oversize=oversize)


def cmd_stop(a) -> None:
    """Cooperative stop through a job-scoped request file; no signal crosses sessions."""
    root = root_dir(a.root)
    job = job_dir(root, a.job)
    token = sys.stdin.readline(4096).strip()
    if not job.is_dir():
        return out(ok=False, error="JOB_NOT_FOUND")
    if (job / "exit.json").exists():
        return out(ok=True, requested=False, detail="already finished", state=state_of(job)["state"])
    req = read_json(job / "job.json") or {}
    expected = req.get("stop_token_sha256")
    if not expected:
        return out(ok=False, error="STOP_UNSUPPORTED_FOR_THIS_JOB", detail="no stop token on record; nothing was signalled")
    if not token or sha256_text(token) != expected:
        return out(ok=False, error="STOP_TOKEN_INVALID")
    write_json(job / "stop.request", {"job_id": job.name, "token_sha256": expected, "requested_utc": utc()})
    slurm = read_json(job / "slurm.json")
    if slurm:
        r = subprocess.run(["scancel", "--signal=TERM", "--full", slurm["slurm_job_id"]], capture_output=True, text=True, timeout=30)
        return out(ok=r.returncode == 0, requested=True, delivered="slurm", signalled="slurm", slurm_job_id=slurm["slurm_job_id"])
    st = state_of(job)
    if st["state"] in ("STARTING", "RUNNING", "STOPPING", "SUBMITTED"):
        return out(ok=True, requested=True, delivered="cooperative", state=st["state"])
    out(ok=False, error="WORKER_NOT_REACHABLE", requested=True, state=st["state"], detail=st.get("detail"))


def cmd_pack(a) -> None:
    """Run folder as tar.gz with a hash manifest; the run files themselves are not changed."""
    root = root_dir(a.root)
    job = job_dir(root, a.job)
    rd = run_dir(job)
    if rd is None:
        raise SystemExit(2)
    files = [p for p in sorted(rd.rglob("*")) if p.is_file() and not p.is_symlink() and not p.name.endswith(".lock")]
    manifest = {"job_id": job.name, "run_id": rd.name, "files": {}}
    for p in files:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        manifest["files"][str(p.relative_to(rd.parent))] = {"sha256": h.hexdigest(), "bytes": p.stat().st_size}
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as tar:
        for p in files:
            tar.add(p, arcname=str(p.relative_to(rd.parent)), recursive=False)
        data = json.dumps(manifest, indent=1, sort_keys=True).encode()
        info = tarfile.TarInfo("RESULT_MANIFEST.json")
        info.size, info.mtime, info.mode = len(data), int(time.time()), 0o600
        tar.addfile(info, io.BytesIO(data))


def cmd_verify(a) -> None:
    import importlib.util
    from .. import RELEASE_ROOT, VERSION
    root = root_dir(a.root)
    manifest = read_json(RELEASE_ROOT / "DEPLOY_MANIFEST.json") or {}
    bad = [rel for rel, h in (manifest.get("files") or {}).items()
           if not (RELEASE_ROOT / rel).is_file() or hashlib.sha256((RELEASE_ROOT / rel).read_bytes()).hexdigest() != h]
    mods = {m: importlib.util.find_spec(m) is not None for m in ("numpy", "scipy", "sklearn", "yaml", "filelock", "certifi",
                                                                   "truststore", "typesafe_sdk", "sentence_transformers", "torch")}
    core = all(mods[m] for m in ("numpy", "scipy", "sklearn", "yaml", "filelock"))
    out(ok=not bad and core and bool(manifest), version=VERSION, release_files=len(manifest.get("files") or {}), mismatched=bad[:20],
        modules=mods, real_data_ready=mods["sentence_transformers"] and mods["torch"], live_ready=mods["typesafe_sdk"],
        python=sys.version.split()[0], root_ok=root.is_dir(), release=RELEASE_ROOT.name)


def cmd_credential(a) -> None:
    root_dir(a.root)
    present = bool(os.environ.get(a.name or ""))
    out(ok=True, server_env_var=a.name, configured=present)


def cmd_data(a) -> None:
    root = root_dir(a.root)
    from .. import datasets, protocols
    if a.fetch:
        if a.confirmed != "yes":
            return out(ok=False, error="DOWNLOAD_NOT_CONFIRMED")
        if a.fetch == "skillret":
            dest = Path(a.skillret).expanduser()
            for item in datasets.download_plan("skillret"):
                datasets.download_file(item["url"], dest / item["path"], item["sha256"], confirmed=True)
        else:
            staging = root / "data" / f".download-minilm-{os.getpid()}"
            try:
                for item in datasets.download_plan("model"):
                    datasets.download_file(item["url"], staging / item["path"], item["sha256"], confirmed=True)
                datasets.import_model(staging, confirmed=True, dest=Path(a.model).expanduser())
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    proto = protocols.load("FRESH_1000")
    sk = datasets.check_skillret(Path(a.skillret).expanduser(), proto) if a.skillret else {"ok": False, "detail": "not set"}
    md = datasets.check_model(Path(a.model).expanduser()) if a.model else {"ok": False, "detail": "not set"}
    out(ok=True, skillret=sk, model=md, root=str(root))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "start", "supervise", "worker", "status", "sync", "stop", "pack", "verify", "credential", "data"):
        s = sub.add_parser(name)
        s.add_argument("--root", required=True)
        if name in ("supervise", "worker", "status", "sync", "stop", "pack"):
            s.add_argument("--job", required=True)
        if name == "sync":
            s.add_argument("--offset", type=int, default=0)
        if name == "credential":
            s.add_argument("--name", default="TYPESAFE_API_KEY")
        if name == "data":
            s.add_argument("--skillret", default="")
            s.add_argument("--model", default="")
            s.add_argument("--fetch", choices=("skillret", "model"))
            s.add_argument("--confirmed", default="no")
    a = p.parse_args(argv)
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
