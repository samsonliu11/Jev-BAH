"""Remote client against the real server agent through a local command shim (no ssh, no network)."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from jevbah_public import RELEASE_ROOT
from jevbah_public.remote import client as C
from jevbah_public.remote import lifecycle as L
from jevbah_public.remote.ssh import BOOT, RemoteError, ServerConfig

DUMMY = "remote-client-dummy-key-0123456789abcXYZ"   #never valid anywhere


class LocalShell:
    """Stands in for SSH: runs the same argv on this computer and records every call."""
    multiplex = False

    def __init__(self):
        self.calls = []

    def run(self, argv, *, input=None, timeout=None):
        self.calls.append(list(argv))
        return subprocess.run(argv, input=input, capture_output=True, timeout=timeout,
                              stdin=None if input is not None else subprocess.DEVNULL)

    def popen(self, argv):
        self.calls.append(list(argv))
        return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def run_python(self, python, script, args, *, stdin_data=b"", timeout=None):
        payload = len(script.encode()).to_bytes(8, "big") + script.encode() + stdin_data
        return self.run([python, "-I", "-B", "-c", BOOT] + args, input=payload, timeout=timeout)

    def popen_python(self, python, script, args):
        proc = self.popen([python, "-I", "-B", "-c", BOOT] + args)
        proc.stdin.write(len(script.encode()).to_bytes(8, "big") + script.encode())
        proc.stdin.flush()
        return proc


def make_remote(root: Path, home: Path, **kw) -> C.Remote:
    cfg = ServerConfig(hostname="server.test", remote_dir=str(root), remote_python=sys.executable, cpu_threads=1, **kw)
    r = C.Remote(cfg, LocalShell())
    r.root = str(root)
    r.info = {"python_ok": True, "cpu_cores": 4, "home": str(home), "workdir": {"state": "created by this app"},
              "deployment": {"current": True, "venv_python": sys.executable},
              "scheduler": {"slurm": False, "login_node_likely": False, "other_detected": []}, "gpu": {"devices": []}}
    return r


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("JEVBAH_HOME", str(tmp_path / "client_home"))
    root = tmp_path / "server"
    (root / "jobs").mkdir(parents=True)
    (root / "home").mkdir()
    (root / ".jevbah-public-root").write_text("")
    (root / "current").symlink_to(RELEASE_ROOT)
    return root


def fake_cfg(n=5, **kw):
    from jevbah_public.engine import RunConfig
    return RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM" if n < 1000 else "PAPER_REPRODUCTION",
                     custom_task_count=n if n < 1000 else None, candidate_source="SYNTHETIC", **kw)


def wait(remote, job, seconds=240, sink=None):
    t = time.time()
    while time.time() - t < seconds:
        res = remote.sync(job, sink=sink)
        if job["state"] in L.TERMINAL | L.UNRESOLVED and not res["more"]:
            return res
        time.sleep(0.5)
    raise AssertionError("job did not settle: " + job["state"])


def test_persistent_run_reconnect_and_verified_download(server, tmp_path):
    from jevbah_public.monitor import MonitorModel
    remote = make_remote(server, tmp_path)
    job = remote.start(fake_cfg(12))
    assert job["state"] == "SUBMITTED" and job["accepted"] and job["process_mode"] == "persistent_ssh"
    assert remote.connected_run(job)
    m = MonitorModel()
    remote.sync(job, sink=m.apply)
    #a second client continues from the saved record; nothing is submitted again
    again = make_remote(server, tmp_path)
    saved = C.Remote.load_job(job["job_id"])
    assert saved["offset"] == job["offset"] and "stop_token" in saved
    wait(again, saved, sink=m.apply)
    assert saved["state"] == "COMPLETED" and saved["exit"]["status"] == "TESTED_WITH_FAKE_PROVIDER"
    assert not [c for c in again.ssh.calls if "run" in c[-5:] or "start" in c[-5:]], "reconnect never submits"
    assert m.foreign_events == 0 and m.duplicate_events == 0 and m.phase_totals()["phase_a_decisions"] == 12
    #the first client sees the same outcome through its own channel
    t = time.time()
    while job["state"] != "COMPLETED" and time.time() - t < 60:
        remote.poll(job)
        time.sleep(0.2)
    assert job["state"] == "COMPLETED" and "EXPERIMENT_RUNNING" in job["milestones"]
    assert not C._advance(job, "RUNNING") and job["state"] == "COMPLETED" and job["refused_transitions"][-1] == "COMPLETED->RUNNING"
    dest = again.download(saved, tmp_path / "dl")
    guard = saved["download_guard"]
    assert guard["failed"] == [] and guard["reconciled"] is True and guard["real_paid_requests"] == 0
    manifest = json.loads((dest / "RESULT_MANIFEST.json").read_text())
    for rel, meta in manifest["files"].items():
        assert hashlib.sha256((dest / rel).read_bytes()).hexdigest() == meta["sha256"]
    assert (dest / saved["run_id"] / "events.jsonl").is_file()
    with pytest.raises(RemoteError, match="DOWNLOAD_FOLDER_EXISTS"):
        again.download(saved, tmp_path / "dl")


def test_an_unacknowledged_persistent_start_is_unknown_and_never_resent(server, tmp_path, monkeypatch):
    remote = make_remote(server, tmp_path)
    calls = []

    def lost(argv):
        calls.append(argv)
        return subprocess.Popen([sys.executable, "-c", "import sys; sys.stderr.write('Connection closed by server.test port 22\\n');"
                                 "sys.exit(255)"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    monkeypatch.setattr(remote.ssh, "popen", lost)
    with pytest.raises(RemoteError, match="START_UNCONFIRMED: SSH_CONNECTION_LOST"):
        remote.start(fake_cfg())
    assert len(calls) == 1
    rec = C.Remote.load_job(remote.last_job["job_id"])
    assert rec["state"] == "UNKNOWN" and "never resent" in rec["detail"]


def test_a_refused_submission_is_failed_not_unknown(server, tmp_path, monkeypatch):
    remote = make_remote(server, tmp_path)
    (server / "jobs" / "20261204t000000-takenid1").mkdir()
    monkeypatch.setattr(C, "new_job_id", lambda: "20261204t000000-takenid1")
    with pytest.raises(RemoteError, match="JOB_ALREADY_EXISTS"):
        remote.start(fake_cfg())
    assert remote.last_job["state"] == "FAILED"


ALL_MODULES = ("numpy", "scipy", "sklearn", "yaml", "filelock", "certifi", "truststore", "sentence_transformers", "torch",
               "typesafe_sdk", "keyring")


def test_missing_server_packages_stop_the_submission_before_anything_is_sent(server, tmp_path):
    from jevbah_public.engine import RunConfig
    remote = make_remote(server, tmp_path)
    remote.info["deployment"]["venv_modules"] = {m: m not in ("sentence_transformers", "torch") for m in ALL_MODULES}
    remote.last_job = {"job_id": "20261204t000000-previous", "state": "COMPLETED"}   #from an earlier run
    probes = []

    def probe():
        probes.append(1)
        return remote.info
    remote.probe = probe
    skillret = RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=3, candidate_source="SKILLRET_LOCAL")
    with pytest.raises(RemoteError, match="REMOTE_DEPENDENCIES_MISSING: sentence_transformers, torch"):
        remote.start(skillret)
    #probe read again; nothing sent, saved or kept from the earlier run
    assert probes == [1] and remote.ssh.calls == [] and remote.last_job is None
    assert not list(C.jobs_dir().glob("*.json"))
    assert C.Remote.server_missing(remote.info, fake_cfg(3)) == []
    #without a venv the worker uses the probing python, so its own packages count
    remote.info["deployment"] = {"current": True, "venv_python": None}
    remote.info["python_modules"] = {m: m != "numpy" for m in ALL_MODULES}
    with pytest.raises(RemoteError, match="REMOTE_DEPENDENCIES_MISSING: numpy"):
        remote.start(fake_cfg(3))
    assert remote.ssh.calls == [] and not list(C.jobs_dir().glob("*.json"))


def test_a_cached_probe_from_before_an_install_does_not_block_the_run(server, tmp_path):
    remote = make_remote(server, tmp_path)
    fresh = dict(remote.info, deployment=dict(remote.info["deployment"], venv_modules={m: True for m in ALL_MODULES}))
    remote.info = dict(remote.info, deployment=dict(remote.info["deployment"], venv_modules={m: m != "numpy" for m in ALL_MODULES}))

    def probe():
        remote.info = fresh
        return fresh
    remote.probe = probe
    job = remote.start(fake_cfg(3))
    assert job["state"] == "SUBMITTED" and remote.last_job is job
    wait(remote, job)
    assert job["state"] == "COMPLETED"


def test_the_probe_reports_the_packages_of_its_python(server, tmp_path):
    remote = make_remote(server, tmp_path)
    info = remote.probe()
    mods = info["python_modules"]
    assert set(mods) == set(ALL_MODULES) and mods["numpy"] is True
    assert info["deployment"]["venv_python"] is None


def test_detached_mode_needs_a_verified_check(server, tmp_path):
    remote = make_remote(server, tmp_path, process_mode="detached")
    with pytest.raises(RemoteError, match="DETACHED_MODE_NOT_VERIFIED"):
        remote.start(fake_cfg())
    assert not [c for c in remote.ssh.calls if "start" in c]
    res = remote.check_process_modes()
    assert res["persistent_ssh"] == "available" and res["detached"] == "verified" and not res["restricted"]
    assert remote.capabilities()["detached"] == "verified"
    job = remote.start(fake_cfg())
    assert job["state"] in ("STARTING", "SUBMITTED") and job["start"]["handshake"]["worker_entered"]
    wait(remote, job)
    assert job["state"] == "COMPLETED"


def test_stop_is_job_scoped_and_reaches_a_running_job(server, tmp_path):
    remote = make_remote(server, tmp_path)
    job = remote.start(fake_cfg(1000))
    t = time.time()
    while "EXPERIMENT_RUNNING" not in job.get("milestones", []) and time.time() - t < 120:
        remote.poll(job)
        time.sleep(0.2)
    res = remote.stop(job)
    assert res["ok"] and res["delivered"].startswith("control") and job["state"] == "STOP_REQUESTED"
    wait(remote, job)
    assert job["state"] == "STOPPED" and job["exit"]["status"] == "CANCELLED_BY_USER"
    legacy = {"job_id": "20261204t212018-aaaaaaaa", "state": "unknown"}
    n = len(remote.ssh.calls)
    assert remote.stop(legacy) == {"ok": False, "error": "STOP_UNSUPPORTED_FOR_THIS_JOB"} and len(remote.ssh.calls) == n


def test_closing_the_app_side_ends_a_persistent_run(server, tmp_path):
    remote = make_remote(server, tmp_path)
    job = remote.start(fake_cfg(1000))
    t = time.time()
    while "ENGINE_STARTED" not in job.get("milestones", []) and time.time() - t < 120:
        remote.poll(job)
        time.sleep(0.2)
    remote.disconnect(job)
    remote.poll(job)
    other = make_remote(server, tmp_path)
    wait(other, job)
    assert job["state"] == "STOPPED" and job["exit"]["stop_reason"] == "CONTROLLER_DISCONNECTED"


def test_sync_records_malformed_and_foreign_events(server, tmp_path):
    remote = make_remote(server, tmp_path)
    job_id = "20261204t000000-syncchk1"
    jd = server / "jobs" / job_id
    rd = jd / "out" / "public-mine"
    rd.mkdir(parents=True)
    (jd / "job.json").write_text("{}")
    (jd / "exit.json").write_text(json.dumps({"state": "COMPLETED", "status": "TESTED_WITH_FAKE_PROVIDER"}))
    lines = [{"event": "run_started", "run_id": "public-mine", "seq": 1}, "not json at all",
             {"event": "x", "run_id": "public-other", "seq": 2}, {"event": "y", "run_id": "public-mine", "seq": 3}]
    (rd / "events.jsonl").write_text("".join((json.dumps(x) if isinstance(x, dict) else x) + "\n" for x in lines))
    record = {"job_id": job_id, "state": "UNKNOWN", "offset": 0}
    got = []
    res = remote.sync(record, sink=got.append)
    assert [e["seq"] for e in got] == [1, 3] and res["foreign"] == 1 and record["state"] == "COMPLETED"
    errors = {e["error"] for e in record["sync_errors"]}
    assert errors == {"MALFORMED_EVENT", "FOREIGN_RUN_EVENTS"}
    assert remote.sync(record, sink=got.append)["events"] == 0 and len(got) == 2, "nothing is delivered twice"


def _pack(remote, job_id):
    return remote.ssh.run(remote.agent_argv(["pack", "--job", job_id])).stdout


def _retar(data, change):
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as src, tarfile.open(fileobj=out, mode="w:gz") as dst:
        for m in src:
            body = src.extractfile(m).read()
            body = change(m.name, body)
            m.size = len(body)
            dst.addfile(m, io.BytesIO(body))
    return out.getvalue()


def test_downloads_are_checked_and_never_rewritten(server, tmp_path, monkeypatch):
    from jevbah_public.secrets_store import REDACTOR
    remote = make_remote(server, tmp_path)
    job = remote.start(fake_cfg(5))
    wait(remote, job)
    good = _pack(remote, job["job_id"])
    runner = remote.ssh.run

    def serve(data):
        monkeypatch.setattr(remote.ssh, "run", lambda argv, **k: subprocess.CompletedProcess(argv, 0, data, b"")
                            if "pack" in argv else runner(argv, **k))
    #a changed byte
    serve(_retar(good, lambda n, b: b + b" " if n.endswith("RUN_CONFIG.json") else b))
    with pytest.raises(RemoteError, match="DOWNLOAD_INTEGRITY_FAILED"):
        remote.download(job, tmp_path / "a")
    assert (tmp_path / "a" / f"remote-{job['job_id']}.REJECTED").is_dir() and not (tmp_path / "a" / f"remote-{job['job_id']}").exists()
    assert any("HASH_MISMATCH" in x for x in job["download_guard"]["failed"])
    #a missing required file
    stripped = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(good), mode="r:gz") as src, tarfile.open(fileobj=stripped, mode="w:gz") as dst:
        for m in src:
            if not m.name.endswith("PUBLIC_RUN_SUMMARY.json"):
                dst.addfile(m, io.BytesIO(src.extractfile(m).read()))
    serve(stripped.getvalue())
    with pytest.raises(RemoteError, match="DOWNLOAD_INTEGRITY_FAILED"):
        remote.download(job, tmp_path / "b")
    assert any("REQUIRED_RESULT_MISSING" in x or "MISSING" in x for x in job["download_guard"]["failed"])
    #a registered key inside a result file: the folder is set aside unchanged
    REDACTOR.register(DUMMY)
    try:
        def plant(name, body):
            return body + DUMMY.encode() if name.endswith("RUN_CONFIG.json") else body
        planted = _retar(good, plant)
        man_fix = io.BytesIO()
        with tarfile.open(fileobj=io.BytesIO(planted), mode="r:gz") as src, tarfile.open(fileobj=man_fix, mode="w:gz") as dst:
            members = [(m, src.extractfile(m).read()) for m in src]
            manifest = json.loads(next(b for m, b in members if m.name == "RESULT_MANIFEST.json"))
            for m, b in members:
                if m.name in manifest["files"]:
                    manifest["files"][m.name]["sha256"] = hashlib.sha256(b).hexdigest()
            for m, b in members:
                if m.name == "RESULT_MANIFEST.json":
                    b = json.dumps(manifest).encode()
                    m.size = len(b)
                dst.addfile(m, io.BytesIO(b))
        serve(man_fix.getvalue())
        with pytest.raises(RemoteError, match="SECRET_FOUND_IN_DOWNLOAD"):
            remote.download(job, tmp_path / "c")
        q = tmp_path / "c" / f"remote-{job['job_id']}.QUARANTINED"
        cfg_file = next(q.glob("*/RUN_CONFIG.json"))
        assert DUMMY.encode() in cfg_file.read_bytes(), "the file is kept byte for byte, not masked"
        assert job["download_guard"]["secrets"]
    finally:
        with REDACTOR._lock:
            REDACTOR._values.discard(DUMMY)


def test_fake_runs_never_carry_a_session_key(server, tmp_path, monkeypatch):
    remote = make_remote(server, tmp_path, credential_mode="session_key")
    sent = []
    real = C.PersistentRun.send

    def spy(self, data):
        sent.append(data)
        return real(self, data)
    monkeypatch.setattr(C.PersistentRun, "send", spy)
    job = remote.start(fake_cfg(), session_key=DUMMY)
    wait(remote, job)
    assert sent and not any(DUMMY.encode() in s for s in sent)
    assert not any(DUMMY in " ".join(c) for c in remote.ssh.calls)
    for p in server.rglob("*"):
        if p.is_file() and not p.is_symlink():
            assert DUMMY.encode() not in p.read_bytes(), p


def test_rc4_settings_migrate_without_losing_fields():
    from jevbah_public import settings
    rc4 = {"hostname": "server.example.org", "port": 2222, "username": "alice", "remote_dir": "/srv/alice/jevbah",
           "cpu_threads": 1, "credential_mode": "none", "scheduler": "none"}
    cfg = ServerConfig.from_dict(rc4)
    assert cfg.process_mode == "persistent_ssh" and cfg.mode == "persistent_ssh"
    assert (cfg.hostname, cfg.port, cfg.username, cfg.remote_dir) == ("server.example.org", 2222, "alice", "/srv/alice/jevbah")
    assert ServerConfig.from_dict({**rc4, "scheduler": "slurm"}).mode == "slurm"
    assert "PROCESS_MODE_SCHEDULER_CONFLICT" in ServerConfig(process_mode="slurm", scheduler="none").validate()
    assert "PROCESS_MODE_UNKNOWN" in ServerConfig(process_mode="daemon").validate()
    kept = settings.clean({"server": {**rc4, "process_mode": "persistent_ssh", "password": "x"}})
    assert kept["server"]["process_mode"] == "persistent_ssh" and "password" not in kept["server"]


def test_legacy_job_records_load_with_canonical_states(tmp_path, monkeypatch):
    monkeypatch.setenv("JEVBAH_HOME", str(tmp_path / "h"))
    C.Remote.save_job({"job_id": "20261204t212018-legacy99", "state": "unknown", "offset": 0})
    rec = C.Remote.load_job("20261204t212018-legacy99")
    assert rec["state"] == "UNKNOWN" and rec["process_mode"] == "legacy-detached"
    C.Remote.save_job({"job_id": "20261204t212018-legacy98", "state": "running"})
    assert C.Remote.load_job("20261204t212018-legacy98")["state"] == "SUBMITTED"
