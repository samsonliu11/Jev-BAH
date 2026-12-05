"""Remote job lifecycle with the server agent as local subprocesses; no ssh, no network."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jevbah_public import RELEASE_ROOT
from jevbah_public.remote import agent as A
from jevbah_public.remote import lifecycle as L

TOKEN = "stop-token-for-tests-0123456789"

STUB_ENGINE = '''
import json, os, signal, sys, time
from dataclasses import dataclass
from pathlib import Path

BEHAVIOUR = (Path(__file__).parent / "BEHAVIOUR").read_text().strip()
if BEHAVIOUR == "import_error":
    raise ImportError("simulated missing dependency")
if BEHAVIOUR == "exit_at_import":
    os._exit(7)
if BEHAVIOUR == "slow_import":
    time.sleep(6)
RESOURCE_PROBES = []


@dataclass
class RunConfig:
    provider_mode: str = "FAKE"
    candidate_source: str = "SYNTHETIC"
    output_dir: str = None
    limits: object = None


def run(cfg, *, secrets=None, sink=None, cancel=None):
    rd = Path(cfg.output_dir) / "public-stub-run"
    rd.mkdir(parents=True)
    sink({"event": "run_started", "run_id": rd.name})
    status = "TESTED_WITH_FAKE_PROVIDER"
    if BEHAVIOUR == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if BEHAVIOUR == "flood":
        chunk = "x" * 1023 + "\\n"
        for _ in range(6 * 1024):
            sys.stdout.write(chunk)
        for _ in range(1024):
            sys.stderr.write(chunk)
        sys.stdout.flush()
    if BEHAVIOUR == "wait_cancel":
        t0 = time.time()
        while not cancel.is_set() and time.time() - t0 < 60:
            time.sleep(0.1)
        status = "CANCELLED_BY_USER" if cancel.is_set() else status
    if BEHAVIOUR != "no_artifacts":
        for name in ("PUBLIC_RUN_SUMMARY.json", "RUN_CONFIG.json", "events.jsonl"):
            (rd / name).write_text("{}\\n")
    return {"status": status, "run_id": rd.name, "reconciled": True, "real_paid_requests": 0}
'''


def make_root(tmp_path, behaviour=None) -> Path:
    """Server folder: marker, jobs, home and current (the real release or a stub engine)."""
    root = tmp_path / "server"
    (root / "jobs").mkdir(parents=True)
    (root / "home").mkdir()
    (root / A.MARKER).write_text("")
    if behaviour is None:
        (root / "current").symlink_to(RELEASE_ROOT)
        return root
    pkg = root / "current" / "jevbah_public"
    (pkg / "remote").mkdir(parents=True)
    for rel in ("__init__.py", "secrets_store.py", "budget.py", "remote/__init__.py", "remote/agent.py"):
        shutil.copy(RELEASE_ROOT / "jevbah_public" / rel, pkg / rel)
    (pkg / "engine.py").write_text(STUB_ENGINE)
    (pkg / "BEHAVIOUR").write_text(behaviour)
    return root


def request(job, **config):
    base = {"provider_mode": "FAKE", "candidate_source": "SYNTHETIC"}
    return {"job_id": job, "config": {**base, **config}, "cpu_threads": 1, "device": "cpu", "credential_mode": "none",
            "stop_token": TOKEN}


def real_request(job, n=5):
    from dataclasses import asdict
    from jevbah_public.engine import RunConfig
    c = asdict(RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM" if n < 1000 else "PAPER_REPRODUCTION",
                         custom_task_count=n if n < 1000 else None, candidate_source="SYNTHETIC"))
    return {**request(job), "config": c}


class Run:
    """agent run as a local subprocess; stdin stays open like a persistent ssh channel."""

    def __init__(self, root, req):
        self.root = root
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        self.proc = subprocess.Popen([sys.executable, "-B", "-m", A.AGENT_TAG, "run", "--root", str(root)], cwd=str(RELEASE_ROOT),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        self.proc.stdin.write(json.dumps(req).encode() + b"\n")
        self.proc.stdin.flush()
        self.job = root / "jobs" / req["job_id"]

    def send(self, line: str):
        self.proc.stdin.write(line.encode() + b"\n")
        self.proc.stdin.flush()

    def finish(self, timeout=180, close=True):
        if close or self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            self.proc.stdin = None
        out, err = self.proc.communicate(timeout=timeout)
        msgs = [json.loads(x[len(A.PROTO):]) for x in out.decode().splitlines() if x.startswith(A.PROTO)]
        return msgs, err.decode()

    def wait_exit(self, seconds=180):
        t = time.time()
        while not (self.job / "exit.json").exists() and time.time() - t < seconds:
            time.sleep(0.2)
        return self.finish()

    def wait_for(self, name, seconds=60):
        t = time.time()
        while time.time() - t < seconds:
            if name in [m.get("milestone") for m in A.milestones(self.job)]:
                return True
            time.sleep(0.1)
        return False


def exit_record(job):
    return json.loads((job / "exit.json").read_text())


#states and transitions
def test_terminal_states_have_no_way_out_and_unknown_is_not_running():
    for t in L.TERMINAL:
        assert all(not L.allowed(t, s) for s in L.STATES if s != t)
    st = L.JobState("RUNNING")
    assert st.advance("UNKNOWN") and st.state == "UNKNOWN" and "Running" not in st.text()
    st = L.JobState("COMPLETED")
    assert not st.advance("RUNNING") and st.state == "COMPLETED" and st.refused == ["COMPLETED->RUNNING"]
    st = L.JobState("SUBMITTED")
    for m in ("WORKER_ENTERED", "ENGINE_STARTED", "WORKER_ENTERED"):
        st.note_milestone(m)
    assert st.state == "RUNNING" and st.milestone == "ENGINE_STARTED"
    assert not L.allowed("CREATED", "RUNNING") and L.allowed("UNKNOWN", "COMPLETED")


def test_submission_is_not_readiness():
    assert L.state_for_milestone("JOB_CREATED") == "SUBMITTED"
    assert L.state_for_milestone("CONFIG_VALIDATED") == "STARTING"
    assert L.state_for_milestone("ENGINE_STARTED") == "RUNNING"


#persistent runs
def test_persistent_success_reports_milestones_and_a_durable_exit(tmp_path):
    root = make_root(tmp_path)
    run = Run(root, real_request("20261204t000000-persist1"))
    t = time.time()
    while not (run.job / "exit.json").exists() and time.time() - t < 180:
        time.sleep(0.2)
    msgs, err = run.finish()
    kinds = [m["type"] for m in msgs]
    assert kinds[0] == "accepted" and kinds[-1] == "exit" and "heartbeat" in kinds
    names = [m["name"] for m in msgs if m["type"] == "milestone"]
    assert names == list(L.MILESTONES), names
    rec = exit_record(run.job)
    assert rec["state"] == "COMPLETED" and rec["status"] == "TESTED_WITH_FAKE_PROVIDER" and rec["returncode"] == 0
    assert rec["real_paid_requests"] == 0 and rec["reconciled"] is True
    assert msgs[-1]["state"] == "COMPLETED" and A.state_of(run.job)["state"] == "COMPLETED"
    assert json.loads((run.job / "status.json").read_text())["state"] == "COMPLETED"
    job = json.loads((run.job / "job.json").read_text())
    assert TOKEN not in json.dumps(job) and job["stop_token_sha256"] == A.sha256_text(TOKEN) and job["process_mode"] == "persistent_ssh"
    assert not (run.job / "pid.json").exists()
    assert run.proc.returncode == 0


@pytest.mark.parametrize("behaviour,error_type,last", [("import_error", "ImportError", "ENVIRONMENT_READY")])
def test_import_failure_is_reported_with_a_sanitized_traceback(tmp_path, behaviour, error_type, last):
    root = make_root(tmp_path, behaviour)
    run = Run(root, request("20261204t000000-importfail"))
    msgs, _ = run.wait_exit()
    rec = exit_record(run.job)
    assert rec["state"] == "FAILED" and rec["error_type"] == error_type and rec["last_milestone"] == last
    assert "simulated missing dependency" in rec["error"] and "Traceback" in rec["traceback"]
    assert "ENGINE_STARTED" not in [m.get("milestone") for m in A.milestones(run.job)]
    assert msgs[-1]["type"] == "exit" and msgs[-1]["state"] == "FAILED"


def test_startup_failure_before_the_engine(tmp_path):
    root = make_root(tmp_path)
    req = real_request("20261204t000000-badconfig")
    req["config"]["no_such_field"] = 1
    run = Run(root, req)
    run.wait_exit()
    rec = exit_record(run.job)
    assert rec["state"] == "FAILED" and rec["error_type"] == "TypeError" and rec["last_milestone"] == "DEPENDENCIES_LOADED"
    assert A.state_of(run.job)["state"] == "FAILED"


def test_immediate_exit_without_a_result(tmp_path):
    root = make_root(tmp_path, "exit_at_import")
    run = Run(root, request("20261204t000000-exitearly"))
    run.wait_exit()
    rec = exit_record(run.job)
    assert rec["state"] == "FAILED" and rec["status"] == "WORKER_EXITED_WITHOUT_RESULT" and rec["returncode"] == 7


def test_signal_termination_is_recorded_without_inventing_a_cause(tmp_path):
    root = make_root(tmp_path, "sigkill")
    run = Run(root, request("20261204t000000-sigkilled"))
    run.wait_exit()
    rec = exit_record(run.job)
    assert rec["state"] == "FAILED" and rec["status"] == "WORKER_ENDED_BY_SIGNAL" and rec["signal"] == signal.SIGKILL
    assert rec["returncode"] is None and "SIGKILL" in rec["detail"] and rec["last_milestone"] == "EXPERIMENT_RUNNING"


def test_large_output_is_bounded_and_never_blocks(tmp_path):
    root = make_root(tmp_path, "flood")
    run = Run(root, request("20261204t000000-floodout"))
    t = time.time()
    run.wait_exit(120)
    rec = exit_record(run.job)
    assert rec["state"] == "COMPLETED" and time.time() - t < 120
    assert (run.job / "worker.log").stat().st_size <= A.LOG_LIMIT and rec["log_bytes_dropped"] > 0
    assert len(rec["log_tail"]) <= 12 and all(len(x) <= 300 for x in rec["log_tail"])


def test_missing_result_files_are_never_reported_as_success(tmp_path):
    root = make_root(tmp_path, "no_artifacts")
    run = Run(root, request("20261204t000000-noresults"))
    run.wait_exit()
    rec = exit_record(run.job)
    assert rec["state"] == "FAILED" and rec["status"] == "RESULT_ARTIFACTS_MISSING"


def test_cancel_before_ready_stops_during_initialization(tmp_path):
    root = make_root(tmp_path, "slow_import")
    run = Run(root, request("20261204t000000-earlystop"))
    assert run.wait_for("ENVIRONMENT_READY", 30)
    run.send("stop " + TOKEN)
    t = time.time()
    while not (run.job / "exit.json").exists() and time.time() - t < 60:
        time.sleep(0.2)
    run.finish()
    rec = exit_record(run.job)
    assert rec["state"] == "STOPPED" and rec["status"] == "STOPPED_BEFORE_ENGINE" and rec["stop_reason"] == "STOP_REQUESTED_BY_USER"
    assert "ENGINE_STARTED" not in [m.get("milestone") for m in A.milestones(run.job)]


def test_a_wrong_control_token_is_ignored(tmp_path):
    root = make_root(tmp_path, "wait_cancel")
    run = Run(root, request("20261204t000000-wrongtok"))
    assert run.wait_for("EXPERIMENT_RUNNING", 30)
    run.send("stop not-the-token")
    time.sleep(2)
    assert not (run.job / "exit.json").exists()
    run.send("stop " + TOKEN)
    run.finish()
    assert exit_record(run.job)["state"] == "STOPPED"


def test_cancel_during_run_through_the_job_scoped_stop_request(tmp_path):
    root = make_root(tmp_path)
    run = Run(root, real_request("20261204t000000-midstop1", n=1000))
    assert run.wait_for("EXPERIMENT_RUNNING", 120)

    def stop(token):
        r = subprocess.run([sys.executable, "-B", "-m", A.AGENT_TAG, "stop", "--root", str(root), "--job", run.job.name],
                           input=(token + "\n").encode(), capture_output=True, cwd=str(RELEASE_ROOT), timeout=60)
        return json.loads(r.stdout.decode().splitlines()[-1])
    assert stop("forged") == {"ok": False, "error": "STOP_TOKEN_INVALID"}
    res = stop(TOKEN)
    assert res["ok"] and res["delivered"] == "cooperative"
    t = time.time()
    while not (run.job / "exit.json").exists() and time.time() - t < 120:
        time.sleep(0.2)
    run.finish()
    rec = exit_record(run.job)
    assert rec["state"] == "STOPPED" and rec["status"] == "CANCELLED_BY_USER" and rec["stop_reason"] == "STOP_REQUESTED_BY_USER"
    assert stop(TOKEN)["detail"] == "already finished"


def test_closing_the_connection_stops_the_run_cooperatively(tmp_path):
    root = make_root(tmp_path, "wait_cancel")
    run = Run(root, request("20261204t000000-connlost"))
    assert run.wait_for("EXPERIMENT_RUNNING", 30)
    run.proc.stdin.close()     #what a dropped ssh channel looks like to the server
    run.finish(close=False)
    rec = exit_record(run.job)
    assert rec["state"] == "STOPPED" and rec["stop_reason"] == "CONTROLLER_DISCONNECTED"


def test_a_job_id_is_accepted_once(tmp_path):
    root = make_root(tmp_path, "wait_cancel")
    first = Run(root, request("20261204t000000-dupe0001"))
    assert first.wait_for("WORKER_ENTERED", 30)
    second = Run(root, request("20261204t000000-dupe0001"))
    out, _ = second.proc.communicate(timeout=60)
    assert json.loads(out.decode().splitlines()[-1]) == {"ok": False, "error": "JOB_ALREADY_EXISTS"}
    first.send("stop " + TOKEN)
    first.finish()
    assert exit_record(first.job)["state"] == "STOPPED"


#detached mode
def test_detached_start_hands_over_and_the_run_completes(tmp_path):
    root = make_root(tmp_path)
    req = {**real_request("20261204t000000-detach01"), "process_mode": "detached"}
    t = time.time()
    r = subprocess.run([sys.executable, "-B", "-m", A.AGENT_TAG, "start", "--root", str(root)], input=json.dumps(req).encode(),
                       capture_output=True, cwd=str(RELEASE_ROOT), timeout=120)
    res = json.loads(r.stdout.decode().splitlines()[-1])
    job = root / "jobs" / req["job_id"]
    assert res["ok"] and res["handshake"]["worker_entered"] and res["state"] == "STARTING"
    assert not (job / "pid.json").exists()
    while not (job / "exit.json").exists() and time.time() - t < 180:
        time.sleep(0.3)
    assert exit_record(job)["state"] == "COMPLETED" and A.state_of(job)["state"] == "COMPLETED"


#status from records only
def _job(root, name, **files):
    job = root / "jobs" / name
    job.mkdir(parents=True)
    for fname, body in files.items():
        (job / fname.replace("_json", ".json")).write_text(json.dumps(body))
    return job


def test_a_live_pid_from_another_session_never_means_running(tmp_path):
    root = make_root(tmp_path, "wait_cancel")
    me = os.getpid()     #alive, but not this job's process: pid reuse and other namespaces look alike
    stale = {"state": "RUNNING", "heartbeat_epoch": time.time() - 300, "worker_pid": me,
             "supervisor": {"pid": me, "pid_namespace": "pid:[1]"}}
    job = _job(root, "20261204t000000-stalehb1", job_json={"process_mode": "detached"}, status_json=stale)
    st = A.state_of(job)
    assert st["state"] == "UNKNOWN" and "no heartbeat" in st["detail"] and st["heartbeat_age"] >= 299
    fresh = dict(stale, heartbeat_epoch=time.time(), supervisor={"pid": 999999, "pid_namespace": "pid:[2]"})
    (job / "status.json").write_text(json.dumps(fresh))
    assert A.state_of(job)["state"] == "RUNNING"


def test_rc4_jobs_stay_unknown_and_are_never_signalled(tmp_path):
    root = make_root(tmp_path, "wait_cancel")
    decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        job = _job(root, "20261204t000000-legacy01", job_json={"job_id": "x", "scheduler": "none"},
                   pid_json={"pid": decoy.pid, "pgid": decoy.pid, "lstart": "x", "job_id": "20261204t000000-legacy01"})
        before = {p.name: p.read_bytes() for p in job.iterdir()}
        st = A.state_of(job)
        assert st["state"] == "UNKNOWN" and "rc4" in st["detail"] and st["process_mode"] == "legacy-detached"
        r = subprocess.run([sys.executable, "-B", "-m", A.AGENT_TAG, "stop", "--root", str(root), "--job", job.name],
                           input=b"anything\n", capture_output=True, cwd=str(RELEASE_ROOT), timeout=60)
        assert json.loads(r.stdout.decode().splitlines()[-1])["error"] == "STOP_UNSUPPORTED_FOR_THIS_JOB"
        assert decoy.poll() is None
        assert {p.name: p.read_bytes() for p in job.iterdir()} == before, "the old job is left exactly as it was"
    finally:
        decoy.kill()


def test_missing_exit_record_and_stale_metadata(tmp_path):
    root = make_root(tmp_path, "wait_cancel")
    job = _job(root, "20261204t000000-noexit01", job_json={"process_mode": "persistent_ssh"})
    old = time.time() - 600
    os.utime(job / "job.json", (old, old))
    assert A.state_of(job)["state"] == "UNKNOWN"
    young = _job(root, "20261204t000000-justsent", job_json={"process_mode": "persistent_ssh"})
    assert A.state_of(young)["state"] == "SUBMITTED"
    legacy = _job(root, "20261204t000000-oldexit1", exit_json={"state": "completed", "status": "TESTED_WITH_FAKE_PROVIDER"})
    assert A.state_of(legacy)["state"] == "COMPLETED"
    odd = _job(root, "20261204t000000-oddexit1", exit_json={"state": "weird"})
    assert A.state_of(odd)["state"] == "UNKNOWN"
    broken = _job(root, "20261204t000000-badstat1", job_json={})
    (broken / "status.json").write_text("{not json")
    os.utime(broken / "job.json", (old, old))
    assert A.state_of(broken)["state"] == "UNKNOWN"
    assert A.state_of(root / "jobs" / "20261204t000000-notthere")["found"] is False


#events
def _events_job(root, name, data: bytes):
    job = _job(root, name, job_json={"process_mode": "persistent_ssh"})
    rd = job / "out" / "public-x-run"
    rd.mkdir(parents=True)
    (rd / "events.jsonl").write_bytes(data)
    return job


def _sync(root, job, offset=0):
    r = subprocess.run([sys.executable, "-B", "-m", A.AGENT_TAG, "sync", "--root", str(root), "--job", job, "--offset", str(offset)],
                       capture_output=True, cwd=str(RELEASE_ROOT), timeout=60)
    return json.loads(r.stdout.decode().splitlines()[-1])


def test_partial_lines_wait_and_oversize_lines_are_reported(tmp_path):
    root = make_root(tmp_path, "wait_cancel")
    _events_job(root, "20261204t000000-partial1", b'{"event": "a", "seq": 1}\n{"event": "b", "se')
    res = _sync(root, "20261204t000000-partial1")
    assert res["events"] == '{"event": "a", "seq": 1}\n' and res["offset"] == 25 and res["job_id"] == "20261204t000000-partial1"
    assert _sync(root, "20261204t000000-partial1", res["offset"])["events"] == ""
    big = b'{"event": "big", "pad": "' + b"x" * (A.EVENT_CHUNK + 10) + b'"}\n{"event": "after"}\n'
    _events_job(root, "20261204t000000-oversize", big)
    res = _sync(root, "20261204t000000-oversize")
    assert res["oversize"]["bytes"] == big.index(b"\n") + 1 and res["more"]
    res = _sync(root, "20261204t000000-oversize", res["offset"])
    assert res["events"] == '{"event": "after"}\n'


#process-mode probe
def test_capability_probe_streams_and_judges_detached_survival(tmp_path):
    script = (RELEASE_ROOT / "jevbah_public/remote/capability_script.py").read_text()
    root = make_root(tmp_path, "wait_cancel")

    def py(args, stdin=b""):
        payload = len(script.encode()).to_bytes(8, "big") + script.encode() + stdin
        from jevbah_public.remote.ssh import BOOT
        r = subprocess.run([sys.executable, "-I", "-B", "-c", BOOT] + args, input=payload, capture_output=True, timeout=60)
        return [json.loads(x) for x in r.stdout.decode().splitlines()]
    out = py(["stream"], b"one\ntwo\nbye\n")
    assert out[0]["type"] == "ready" and [o.get("text") for o in out if o["type"] == "pong"] == ["one", "two"]
    #a probe that stopped beating before the session ended is unsupported
    d = root / "diagnostics" / "capability-abc123"
    d.mkdir(parents=True)
    now = time.time()
    (d / "beats.jsonl").write_text("".join(json.dumps({"epoch": now - 10 + i * 0.25}) + "\n" for i in range(4)))
    res = py(["check", str(root), "abc123", str(now - 9)])[-1]
    assert res["detached"] == "unsupported" and res["cleaned"] and not d.exists()
    launched = py(["launch", str(root), "def456"])[-1]
    assert launched["ok"]
    time.sleep(4)
    res = py(["check", str(root), "def456", str(launched["returned_epoch"])])[-1]
    assert res["detached"] == "verified" and res["seconds_after_session"] > 2
    t = time.time()
    while (root / "diagnostics" / "capability-def456").exists() and time.time() - t < 5:
        time.sleep(0.2)
    assert py(["check", str(tmp_path / "elsewhere"), "x", "0"])[-1]["error"] == "NOT_DEPLOYED"


#safety of the server code
def test_agent_never_signals_other_processes():
    text = (RELEASE_ROOT / "jevbah_public/remote/agent.py").read_text()
    for forbidden in ("os.kill(", "os.killpg(", "pkill", "killall", "kill -"):
        assert forbidden not in text, forbidden
    #the supervisor signals only the child it started
    assert text.count("child.send_signal(") == 1 and text.count("child.kill()") == 1
    for path in (RELEASE_ROOT / "jevbah_public").rglob("*.py"):
        body = path.read_text()
        assert "pkill" not in body and "killall" not in body, path


def test_worker_environment_drops_credentials_for_fake_runs(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "x" * 20)
    monkeypatch.setenv("OTHER_SERVICE_TOKEN", "y" * 20)
    env = A.worker_env(Path("/srv/x"), {"cpu_threads": 1, "credential_mode": "none", "server_env_var": "TYPESAFE_API_KEY",
                                         "config": {"provider_mode": "FAKE"}})
    assert "TYPESAFE_API_KEY" not in env and "OTHER_SERVICE_TOKEN" not in env
    assert env["OMP_NUM_THREADS"] == "1" and env["CUDA_VISIBLE_DEVICES"] == "" and env["TOKENIZERS_PARALLELISM"] == "false"
    live = A.worker_env(Path("/srv/x"), {"cpu_threads": 1, "credential_mode": "server_env", "server_env_var": "TYPESAFE_API_KEY",
                                          "config": {"provider_mode": "LIVE"}})
    assert live["TYPESAFE_API_KEY"] == "x" * 20 and "OTHER_SERVICE_TOKEN" not in live
