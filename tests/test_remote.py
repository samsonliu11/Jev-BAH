"""Remote execution: validation and command safety; an isolated local sshd when JEVBAH_TEST_SSHD=1."""
import hashlib
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from jevbah_public.remote import client as C
from jevbah_public.remote import ssh as S
from jevbah_public.remote.ssh import RemoteError, ServerConfig

DUMMY = "remote-test-dummy-key-0123456789abcdefXYZ"   #dummy key, never valid anywhere


def cfg(**kw):
    base = dict(hostname="server.example.org", port=22, username="alice", remote_dir="~/jevbah-work", auth_method="agent")
    base.update(kw)
    return ServerConfig(**base)


#validation and injection
@pytest.mark.parametrize("host", ["-oProxyCommand=touch x", "a;b", "host name", "a$(id)", "", "x" * 300, "a..b", "-p"])
def test_bad_hostnames_are_refused(host):
    assert "HOSTNAME_INVALID" in cfg(hostname=host).validate()


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "login.cluster.example.edu", "node-01"])
def test_good_hostnames(host):
    assert cfg(hostname=host).validate() == []


@pytest.mark.parametrize("path,code", [
    ("/", "REMOTE_DIR_TOO_BROAD"), ("~", "REMOTE_DIR_INVALID"), ("~/", "REMOTE_DIR_TOO_BROAD"), ("/home", "REMOTE_DIR_TOO_BROAD"),
    ("/tmp", "REMOTE_DIR_TOO_BROAD"), ("/data", "REMOTE_DIR_TOO_BROAD"), ("/srv/../etc/x", "REMOTE_DIR_TRAVERSAL"),
    ("relative/dir", "REMOTE_DIR_INVALID"), ("/tmp/a b", "REMOTE_DIR_INVALID"), ("~/x;rm -rf ~", "REMOTE_DIR_INVALID"),
    ("/tmp/$(id)", "REMOTE_DIR_INVALID"), ("", "REMOTE_DIR_INVALID"),
])
def test_remote_dir_bounds(path, code):
    problems = cfg(remote_dir=path).validate()
    assert any(p.startswith(code) for p in problems), problems


def test_other_fields_are_validated(tmp_path):
    pub = tmp_path / "id_test.pub"
    pub.write_text("public half only")
    cases = {"USERNAME_INVALID": dict(username="root;id"), "PORT_INVALID": dict(port=70000),
             "REMOTE_PYTHON_INVALID": dict(remote_python="python3; rm -rf ~"), "AUTH_METHOD_UNKNOWN": dict(auth_method="password"),
             "SSH_KEY_FILE_NOT_FOUND": dict(auth_method="key", key_file=str(tmp_path / "missing")),
             "SSH_KEY_FILE_IS_PUBLIC_KEY": dict(auth_method="key", key_file=str(pub)),
             "SSH_CONFIG_HOST_INVALID": dict(auth_method="config", config_host="-oProxyCommand=x"),
             "GPU_DEVICE_ID_INVALID": dict(device="cuda", gpu_id=None), "CPU_THREADS_INVALID": dict(cpu_threads=0),
             "SCHEDULER_UNSUPPORTED": dict(scheduler="pbs"), "SLURM_TIME_LIMIT_REQUIRED": dict(scheduler="slurm"),
             "SLURM_PARTITION_INVALID": dict(scheduler="slurm", time_limit="1:00:00", partition="gpu;id"),
             "SERVER_ENV_VAR_INVALID": dict(server_env_var="A B"), "CREDENTIAL_MODE_UNKNOWN": dict(credential_mode="upload"),
             "REMOTE_SKILLRET_DIR_INVALID": dict(remote_skillret_dir="/x/../../etc")}
    for code, kw in cases.items():
        assert code in cfg(**kw).validate(), code
    with pytest.raises(RemoteError, match="SERVER_CONFIG_INVALID"):
        S.SSH(cfg(hostname="a;b"))


def test_quoting_and_option_safety(tmp_path):
    assert S.quote_command(["echo", "a b", "$(id)", "x;y"]) == "echo 'a b' '$(id)' 'x;y'"
    with pytest.raises(RemoteError):
        S.quote_command(["echo", "a\nb"])
    ssh = S.SSH(cfg(port=2222), app_dir=tmp_path / "ssh", ssh_config="/dev/null", user_known_hosts=str(tmp_path / "kh"), multiplex=False)
    argv = ssh.argv(["echo", "hello world"])
    joined = " ".join(argv)
    assert "StrictHostKeyChecking=yes" in argv and "BatchMode=yes" in argv and "ForwardAgent=no" in argv
    assert "StrictHostKeyChecking=no" not in joined and "accept-new" not in joined
    assert argv[argv.index("--") + 1] == "server.example.org" and argv[-1] == "echo 'hello world'"
    assert argv[argv.index("-p") + 1] == "2222" and argv[argv.index("-l") + 1] == "alice"
    kh = [a for a in argv if a.startswith("UserKnownHostsFile=")][0]
    assert str(tmp_path / "kh") in kh and str(tmp_path / "ssh" / "known_hosts") in kh


def test_public_settings_never_hold_secrets():
    names = set(ServerConfig().public_dict())
    assert not {n for n in names if any(w in n for w in ("password", "passphrase", "secret", "private", "token"))}
    from jevbah_public.settings import SERVER_FIELDS
    assert set(SERVER_FIELDS) <= names


@pytest.mark.parametrize("text,code", [
    ("Host key verification failed.", "SSH_HOST_KEY_NOT_VERIFIED"),
    ("WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!", "SSH_HOST_KEY_NOT_VERIFIED"),
    ("alice@h: Permission denied (publickey).", "SSH_AUTHENTICATION_FAILED"),
    ("ssh: Could not resolve hostname nope: nodename nor servname provided", "SSH_HOST_NOT_FOUND"),
    ("ssh: connect to host 127.0.0.1 port 1: Connection refused", "SSH_CONNECTION_REFUSED"),
    ("ssh: connect to host h port 22: Operation timed out", "SSH_CONNECTION_TIMEOUT"),
    ("Connection closed by server.example.org port 22", "SSH_CONNECTION_LOST"),
])
def test_ssh_errors_are_classified(text, code):
    assert S.classify(text, 255) == code


def test_fingerprint_matches_ssh_keygen(tmp_path):
    keygen = shutil.which("ssh-keygen")
    if not keygen:
        pytest.skip("ssh-keygen not installed")
    subprocess.run([keygen, "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / "k")], check=True)
    blob = (tmp_path / "k.pub").read_text().split()[1]
    expected = subprocess.run([keygen, "-lf", str(tmp_path / "k.pub")], capture_output=True, text=True).stdout.split()[1]
    assert S.fingerprint(blob) == expected


def test_trusted_keys_are_kept_apart_and_changes_detected(tmp_path):
    keygen = shutil.which("ssh-keygen")
    if not keygen:
        pytest.skip("ssh-keygen not installed")
    blobs = []
    for n in ("a", "b"):
        subprocess.run([keygen, "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / n)], check=True)
        blobs.append((tmp_path / f"{n}.pub").read_text().split()[1])
    user_kh = tmp_path / "user_known_hosts"
    user_kh.write_text("")
    ssh = S.SSH(cfg(hostname="127.0.0.1", port=2200), app_dir=tmp_path / "app", ssh_config="/dev/null",
                user_known_hosts=str(user_kh), multiplex=False)
    keys = [{"type": "ssh-ed25519", "key": blobs[0], "fingerprint": S.fingerprint(blobs[0]), "pattern": "[127.0.0.1]:2200"}]
    assert ssh.host_key_state(keys)[0] == "unknown"
    ssh.trust(keys)
    ssh.trust(keys)
    assert (tmp_path / "app/known_hosts").read_text().count(blobs[0]) == 1 and user_kh.read_text() == ""
    assert oct((tmp_path / "app/known_hosts").stat().st_mode & 0o777) == "0o600"
    assert ssh.host_key_state(keys)[0] == "known"
    other = [dict(keys[0], key=blobs[1], fingerprint=S.fingerprint(blobs[1]))]
    assert ssh.host_key_state(other)[0] == "changed"


def test_askpass_refuses_host_key_questions(monkeypatch):
    from jevbah_public.remote import askpass
    for prompt in ("Are you sure you want to continue connecting (yes/no/[fingerprint])?", "Host key fingerprint is SHA256:x"):
        monkeypatch.setattr(sys, "argv", ["askpass", prompt])
        assert askpass.main() == 1


#bundle and download safety
def test_bundle_excludes_private_files(tmp_path):
    root = tmp_path / "rel"
    for rel in ("run.py", "README.txt", "jevbah_public/a.py", "research_core/src/x.py", "research_core/src/x.py.sha256",
                "research_core/tests/test_x.py", ".env", ".env.local", "jevbah_public/.env", "id_ed25519", "jevbah_public/key.pem",
                ".venv/lib/site.py", "jevbah_public/__pycache__/a.cpython-312.pyc", "data/ledger.sqlite", "data/run.log",
                "jevbah_public/remote/known_hosts", "notes.md", "research_core/index_cache/v.npy"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    got = set(C.bundle_files(root))
    assert got == {"run.py", "README.txt", "jevbah_public/a.py", "research_core/src/x.py", "research_core/src/x.py.sha256",
                   "research_core/tests/test_x.py"}


def test_bundle_refuses_a_registered_key(tmp_path):
    from jevbah_public.secrets_store import SecretStore
    root = tmp_path / "rel"
    (root / "jevbah_public").mkdir(parents=True)
    (root / "jevbah_public/a.py").write_text("x = 1\n")
    manifest, archive = C.build_bundle(root)
    assert "DEPLOY_MANIFEST.json" in manifest["files"] and manifest["release_id"].count("-") >= 1
    assert C.build_bundle(root)[1] == archive, "the archive is deterministic"
    s = SecretStore()
    s.set(DUMMY)
    (root / "jevbah_public/b.py").write_text(f"k = '{DUMMY}'\n")
    with pytest.raises(RemoteError, match="SECRET_FOUND_IN_UPLOAD"):
        C.build_bundle(root)


def _tar(members):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        for name, kind in members:
            info = tarfile.TarInfo(name)
            if kind == "file":
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
            elif kind == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(info)
    return raw.getvalue()


@pytest.mark.parametrize("members", [[("../evil", "file")], [("/abs", "file")], [("a/../../evil", "file")], [("link", "link")]])
def test_safe_extract_refuses_unsafe_members(tmp_path, members):
    with pytest.raises(RemoteError, match="UNSAFE_DOWNLOAD_MEMBER"):
        C.safe_extract(_tar(members), tmp_path / "dest")
    assert not (tmp_path / "evil").exists()


def test_safe_extract_writes_private_files(tmp_path):
    names = C.safe_extract(_tar([("run/a.json", "file")]), tmp_path / "d")
    assert names == ["run/a.json"] and oct((tmp_path / "d/run/a.json").stat().st_mode & 0o777) == "0o600"


#isolated sshd on 127.0.0.1, opt in; no other server is contacted
SSHD = shutil.which("sshd") or ("/usr/sbin/sshd" if Path("/usr/sbin/sshd").exists() else None)
needs_sshd = pytest.mark.skipif(not (os.environ.get("JEVBAH_TEST_SSHD") == "1" and SSHD and shutil.which("ssh")),
                                reason="set JEVBAH_TEST_SSHD=1 to start an isolated sshd on 127.0.0.1")


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


NVIDIA_SMI = """#!/bin/sh
case "$*" in
  *index,name*) echo "0, Test GPU, 16384, 512, 550.54";;
  *utilization*) echo "0, 7, 512, 16384";;
  *) echo "| NVIDIA-SMI 550.54   Driver Version: 550.54   CUDA Version: 12.4 |";;
esac
"""


class ServerDir(type(Path())):
    """Test server folder that also carries its port."""
    port = 0


@pytest.fixture(scope="module")
def sshd(tmp_path_factory):
    if not (os.environ.get("JEVBAH_TEST_SSHD") == "1" and SSHD):
        pytest.skip("set JEVBAH_TEST_SSHD=1")
    d = ServerDir(tmp_path_factory.mktemp("sshd"))
    for name in ("host_key", "client_key", "other_key"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / name), "-C", "test"], check=True)
    shutil.copy(d / "client_key.pub", d / "authorized_keys")
    os.chmod(d / "authorized_keys", 0o600)
    (d / "user_known_hosts").write_text("")
    (d / "bin").mkdir()
    (d / "empty_wheels").mkdir()
    port = _free_port()
    (d / "sshd_config").write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {d}/host_key\nAuthorizedKeysFile {d}/authorized_keys\n"
        "PasswordAuthentication no\nKbdInteractiveAuthentication no\nUsePAM no\nStrictModes no\n"
        f"PidFile {d}/sshd.pid\nSetEnv PIP_NO_INDEX=1 PIP_FIND_LINKS={d}/empty_wheels PATH={d}/bin:/usr/bin:/bin:/usr/sbin:/sbin\n")
    subprocess.run([SSHD, "-f", str(d / "sshd_config"), "-E", str(d / "sshd.log")], check=True)
    for _ in range(100):
        if (d / "sshd.pid").exists():
            break
        time.sleep(0.05)
    ServerDir.port = port
    yield d
    try:
        os.kill(int((d / "sshd.pid").read_text()), signal.SIGTERM)
    except (OSError, ValueError):
        pass


def server_cfg(d, **kw):
    base = dict(hostname="127.0.0.1", port=d.port, auth_method="key", key_file=str(d / "client_key"),
                remote_dir=str(d / "remote_root"), remote_python=sys.executable, cpu_threads=2, timeout=10)
    base.update(kw)
    return ServerConfig(**base)


def make_ssh(d, multiplex=False, **kw):
    return S.SSH(server_cfg(d, **kw), app_dir=d / "app_ssh", ssh_config="/dev/null", user_known_hosts=str(d / "user_known_hosts"),
                 multiplex=multiplex)


@pytest.fixture(scope="module")
def remote(sshd, tmp_path_factory):
    home = tmp_path_factory.mktemp("remote_home")
    mp = pytest.MonkeyPatch()
    mp.setenv("JEVBAH_HOME", str(home))
    ssh = make_ssh(sshd)
    state, keys = ssh.host_key_state()
    assert state == "unknown"
    with pytest.raises(RemoteError, match="SSH_HOST_KEY_NOT_VERIFIED"):
        ssh.run(["true"])
    ssh.trust(keys)
    assert ssh.host_key_state()[0] == "known"
    r = C.Remote(ssh.cfg, ssh)
    r.home = home
    yield r
    mp.undo()


@needs_sshd
def test_connection_failures_are_classified(sshd):
    with pytest.raises(RemoteError, match="SSH_CONNECTION_REFUSED"):
        S.SSH(server_cfg(sshd, port=_free_port()), app_dir=sshd / "app_ssh", ssh_config="/dev/null",
              user_known_hosts=str(sshd / "user_known_hosts"), multiplex=False).connect()


@needs_sshd
def test_connect_disconnect_and_auth_failure(remote, sshd):
    ssh = make_ssh(sshd, multiplex=True)
    assert ssh.connect() > 0 and ssh.connected()
    ssh.disconnect()
    assert not ssh.connected()
    with pytest.raises(RemoteError, match="SSH_AUTHENTICATION_FAILED"):
        make_ssh(sshd, key_file=str(sshd / "other_key")).run(["true"])


@needs_sshd
def test_a_second_connect_reuses_the_shared_connection(remote, sshd, monkeypatch):
    ssh = make_ssh(sshd, multiplex=True)
    calls = []
    real = S.subprocess.run

    def spy(cmd, *a, **k):
        calls.append(list(cmd))
        return real(cmd, *a, **k)

    monkeypatch.setattr(S.subprocess, "run", spy)
    try:
        ssh.connect()
        ssh.connect()
        masters = [c for c in calls if "ControlMaster=yes" in c]
        assert len(masters) == 1 and ssh.connected()
        #a socket left by an ended master must not make the next connect unshared
        pid = int(re.search(r"pid=(\d+)", ssh._check().stderr).group(1))
        os.kill(pid, signal.SIGKILL)
        for _ in range(100):
            if not ssh.connected():
                break
            time.sleep(0.05)
        stale = re.search(r"Control socket connect\((.+)\): Connection refused", ssh._check().stderr)
        assert stale and Path(stale.group(1)).exists()
        ssh.connect()
        assert ssh.connected()
        assert len([c for c in calls if "ControlMaster=yes" in c]) == 2
    finally:
        ssh.disconnect()


@needs_sshd
def test_changed_host_key_is_refused(remote, sshd, tmp_path):
    ssh = S.SSH(server_cfg(sshd), app_dir=tmp_path / "app2", ssh_config="/dev/null", user_known_hosts=str(sshd / "user_known_hosts"),
                multiplex=False)
    blob = (sshd / "other_key.pub").read_text().split()[1]
    ssh.trust([{"type": "ssh-ed25519", "key": blob, "pattern": f"[127.0.0.1]:{sshd.port}"}])
    assert ssh.host_key_state()[0] == "changed"
    with pytest.raises(RemoteError, match="SSH_HOST_KEY_NOT_VERIFIED"):
        ssh.run(["true"])


@needs_sshd
def test_probe_reports_hardware_and_refuses_foreign_dirs(remote, sshd):
    (sshd / "bin/nvidia-smi").write_text(NVIDIA_SMI)
    os.chmod(sshd / "bin/nvidia-smi", 0o755)
    try:
        info = remote.test_connection()
    finally:
        (sshd / "bin/nvidia-smi").unlink()
    assert info["python_ok"] and info["workdir"]["state"] == "missing" and info["latency_ms"] >= 0
    g = info["gpu"]
    assert g["detected"] and g["devices"][0]["name"] == "Test GPU" and g["devices"][0]["memory_total_mib"] == 16384
    assert g["cuda_driver_version"] == "12.4"
    remote.cfg.device, remote.cfg.gpu_id = "cuda", 3
    assert "GPU_DEVICE_NOT_FOUND" in remote.execution_availability(info)["problems"]
    remote.cfg.device, remote.cfg.gpu_id = "cpu", None
    foreign = sshd / "someone_elses_project"
    foreign.mkdir()
    (foreign / "paper.tex").write_text("keep me")
    other = C.Remote(server_cfg(sshd, remote_dir=str(foreign)), make_ssh(sshd, remote_dir=str(foreign)))
    assert other.probe()["workdir"]["state"].endswith("(refused)")
    with pytest.raises(RemoteError, match="REMOTE_DIR_IN_USE_BY_OTHER_FILES"):
        other.deploy()
    assert sorted(p.name for p in foreign.iterdir()) == ["paper.tex"] and (foreign / "paper.tex").read_text() == "keep me"


@needs_sshd
def test_deploy_verify_and_hash_failure_rolls_back(remote, sshd):
    res = remote.deploy()
    root = Path(remote.root)
    assert res["ok"] and (root / ".jevbah-public-root").is_file() and (root / "current").is_symlink()
    current = os.readlink(root / "current")
    check = remote.verify()
    assert check["ok"] and not check["mismatched"]
    deployed = root / "current"
    assert not list(deployed.rglob(".env*")) and not (deployed / ".venv").exists() and not list(deployed.rglob("*.pyc"))
    manifest, archive = C.build_bundle()
    bad = dict(manifest, files=dict(manifest["files"], **{"run.py": "0" * 64}), release_id="1.0.0rc4-badbadbadbad")
    out = remote._receiver(["deploy", remote.root], C._framed(bad) + archive)
    assert not out.get("ok")
    assert not (root / "releases" / "1.0.0rc4-badbadbadbad").exists() and os.readlink(root / "current") == current
    assert not [p for p in (root / "releases").iterdir() if p.name.startswith(".")], "no partial release left behind"


@needs_sshd
def test_failed_dependency_install_removes_the_new_venv(remote, sshd):
    remote.info = None
    remote.probe()
    venv = Path(remote.root) / "venv"
    assert not venv.exists()
    with pytest.raises(RemoteError, match="REMOTE_DEPENDENCY_INSTALL_FAILED"):
        remote.install_dependencies(real_data=False)   #the test server has no package index
    assert not venv.exists()


@needs_sshd
def test_remote_dataset_upload_and_verification(remote, tmp_path):
    remote.info = None
    status = remote.data_status()
    assert status["ok"] and not status["skillret"]["ok"] and status["skillret"]["files"]["queries_test"] == "MISSING"
    with pytest.raises(PermissionError, match="DOWNLOAD_NOT_CONFIRMED"):
        remote.data_fetch("skillret", confirmed=False)
    rels = ["data/queries/test.jsonl", "data/skills/test.jsonl"]
    real = os.environ.get("JEVBAH_TEST_SKILLRET_DIR")
    src = Path(real) if real else tmp_path / "skillret_copy"
    if not real:
        for r in rels:
            (src / r).parent.mkdir(parents=True, exist_ok=True)
            (src / r).write_text('{"id": "not the real split"}\n')
    digest = lambda base: {r: hashlib.sha256((base / r).read_bytes()).hexdigest() for r in rels}  # noqa: E731
    before = digest(src)
    res = remote.data_upload("skillret", src, rels)
    assert res["ok"] and res["files"] == 2
    again = remote.data_upload("skillret", src, rels)
    assert again["ok"] and again["reused"], "identical content is reused, never rewritten"
    st = remote.data_status()["skillret"]
    expected = "VERIFIED" if real else "HASH_MISMATCH"
    assert st["files"] == {"queries_test": expected, "skills_test": expected} and st["ok"] == bool(real)
    assert digest(src) == before, "the local copy is only read"
    other = tmp_path / "other"
    for r in rels:
        (other / r).parent.mkdir(parents=True, exist_ok=True)
        (other / r).write_text("different\n")
    with pytest.raises(RemoteError, match="DATA_TARGET_EXISTS_WITH_OTHER_CONTENT"):
        remote.data_upload("skillret", other, rels)


def _wait(remote, job, monitor=None, states=("SUBMITTING", "SUBMITTED", "STARTING", "RUNNING", "STOP_REQUESTED", "STOPPING"),
          seconds=300):
    t = time.time()
    while time.time() - t < seconds:
        s = remote.sync(job, sink=monitor.apply if monitor else None)
        if s["status"].get("state") not in states and not s.get("more"):
            while remote.sync(job, sink=monitor.apply if monitor else None)["events"]:
                pass
            return s["status"]
        time.sleep(0.5)
    raise AssertionError("remote job did not finish")


@needs_sshd
def test_remote_fake_run_with_reconnect_and_download(remote, sshd, tmp_path):
    from jevbah_public.engine import RunConfig
    from jevbah_public.monitor import MonitorModel
    remote.info = None
    m = MonitorModel()
    job = remote.start(RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=30, candidate_source="SYNTHETIC"))
    #accepted by the server is not running yet (rc4 reported "running" here)
    assert job["state"] == "SUBMITTED" and job["accepted"] and job["process_mode"] == "persistent_ssh"
    remote.sync(job, sink=m.apply)
    #a new client continues from the saved offset, like a reconnect
    again = C.Remote(remote.cfg, make_ssh(sshd))
    saved = C.Remote.load_job(job["job_id"])
    assert saved["offset"] == job["offset"]
    status = _wait(again, saved, m)
    assert status["state"] == "COMPLETED" and status["status"] == "TESTED_WITH_FAKE_PROVIDER" and saved["state"] == "COMPLETED"
    assert m.foreign_events == 0 and m.duplicate_events == 0
    t = m.phase_totals()
    assert t["phase_a_decisions"] == 30 and t["phase_a_jev_calls"] + t["phase_b_calls"] == 30 and t["stale_events"] == 0
    before = m.duplicate_events
    again.sync(saved, sink=m.apply)
    assert m.duplicate_events == before, "nothing is re-delivered after the end"
    dest = again.download(saved, tmp_path / "dl")
    assert (dest / status["run_id"] / "events.jsonl").is_file() and saved["download_guard"]["failed"] == []
    with pytest.raises(RemoteError, match="DOWNLOAD_FOLDER_EXISTS"):
        again.download(saved, tmp_path / "dl")   #never overwrites an earlier download


@needs_sshd
def test_a_persistent_run_keeps_its_own_connection(remote, sshd):
    from jevbah_public.engine import RunConfig
    shared = C.Remote(remote.cfg, make_ssh(sshd, multiplex=True))
    shared.ssh.connect()
    job = shared.start(RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=10, candidate_source="SYNTHETIC"))
    args = shared.runs[job["job_id"]].proc.args
    assert "ControlPath=none" in args and "ControlMaster=no" in args
    shared.ssh.disconnect()       #closing the shared connection leaves the run alone
    assert not shared.ssh.connected()
    status = _wait(shared, job)
    assert status["state"] == "COMPLETED" and job["state"] == "COMPLETED"


@needs_sshd
def test_a_job_id_is_dispatched_once(remote, sshd):
    req = {"job_id": "20261204t000000-dupcheck", "config": {}, "scheduler": "slurm", "slurm": {"time_limit": "1"}}
    (sshd / "bin/sbatch").write_text("#!/bin/sh\nexit 1\n")
    os.chmod(sshd / "bin/sbatch", 0o755)
    try:
        first = remote.agent(["start"], input=json.dumps(req).encode())
        second = remote.agent(["start"], input=json.dumps(req).encode())
    finally:
        (sshd / "bin/sbatch").unlink()
    assert first["error"] == "SLURM_SUBMIT_FAILED" and second == {"ok": False, "error": "JOB_ALREADY_EXISTS"}


@needs_sshd
def test_unconfirmed_start_is_never_resent(remote, monkeypatch):
    from jevbah_public.engine import RunConfig
    remote.info = None
    assert remote.check_process_modes()["detached"] == "verified"
    remote.cfg.process_mode = "detached"
    calls = []

    def lost(args, **k):
        calls.append(args[0])
        raise RemoteError("SSH_CONNECTION_LOST")
    monkeypatch.setattr(remote, "agent", lost)
    try:
        with pytest.raises(RemoteError):
            remote.start(RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=5))
    finally:
        remote.cfg.process_mode = ""
    #rc4 called this start_unconfirmed; rc5 keeps the reason in the unknown state
    assert calls == ["start"] and remote.last_job["state"] == "UNKNOWN"
    saved = C.Remote.load_job(remote.last_job["job_id"])
    assert saved["state"] == "UNKNOWN" and saved["error"].startswith("START_UNCONFIRMED")


@needs_sshd
def test_stop_signals_only_the_recorded_worker(remote, sshd):
    """Stop is a job-scoped request with the job's token; the supervisor signals only its own child."""
    from jevbah_public.engine import RunConfig
    decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "jevbah_public.remote.agent"],
                             start_new_session=True)
    try:
        job = remote.start(RunConfig(provider_mode="FAKE", experiment_mode="PAPER_REPRODUCTION", round_id="FRESH_1000"))
        jobdir = Path(remote.root) / "jobs" / job["job_id"]
        t = time.time()
        while "ENGINE_STARTED" not in job.get("milestones", []) and time.time() - t < 120:
            remote.poll(job)
            time.sleep(0.2)
        assert not (jobdir / "pid.json").exists(), "no pid is recorded for another session to signal"
        #a forged token is refused and nothing is requested
        res = remote.agent(["stop", "--job", job["job_id"]], input=b"forged-token-0000\n")
        assert res == {"ok": False, "error": "STOP_TOKEN_INVALID"} and not (jobdir / "stop.request").exists()
        res = remote.stop(job)
        assert res["ok"] and res["delivered"] == "control+cooperative" and (jobdir / "stop.request").exists()
        status = _wait(remote, job)
        assert status["status"] == "CANCELLED_BY_USER" and status["stop_requested"] and status["state"] == "STOPPED"
        assert decoy.poll() is None, "another process with the same command text survives"
    finally:
        decoy.kill()


@needs_sshd
def test_session_key_never_leaves_memory(remote, sshd, monkeypatch, tmp_path):
    from jevbah_public.engine import RunConfig
    from jevbah_public.secrets_store import REDACTOR
    REDACTOR.register(DUMMY)
    remote.cfg.credential_mode = "session_key"
    seen = []
    real, real_popen = S.subprocess.run, S.subprocess.Popen

    def spy(argv, *a, **k):
        seen.append(list(argv))
        return real(argv, *a, **k)

    def spy_popen(argv, *a, **k):
        seen.append(list(argv))
        return real_popen(argv, *a, **k)
    monkeypatch.setattr(S.subprocess, "run", spy)
    monkeypatch.setattr(S.subprocess, "Popen", spy_popen)
    try:
        #live mode with synthetic candidates is refused by the plan
        job = remote.start(RunConfig(provider_mode="LIVE", experiment_mode="CUSTOM", custom_task_count=3, candidate_source="SYNTHETIC"),
                           session_key=DUMMY)
        status = _wait(remote, job)
    finally:
        remote.cfg.credential_mode = "none"
    assert status["state"] == "FAILED" and "RUN_BLOCKED" in status.get("error", "")
    assert seen and not any(DUMMY in " ".join(a) for a in seen), "never in ssh arguments"
    for base in (Path(remote.root), remote.home, sshd / "app_ssh"):
        for p in base.rglob("*"):
            if p.is_file() and not p.is_symlink():
                assert DUMMY.encode() not in p.read_bytes(), p
    assert DUMMY not in json.dumps(C.Remote.load_job(job["job_id"]))


@needs_sshd
def test_live_without_a_credential_is_refused(remote):
    from jevbah_public.engine import RunConfig
    live = RunConfig(provider_mode="LIVE", experiment_mode="CUSTOM", custom_task_count=3, candidate_source="SYNTHETIC")
    with pytest.raises(RemoteError, match="REMOTE_CREDENTIAL_NOT_CONFIGURED"):
        remote.start(live)
    remote.cfg.credential_mode = "session_key"
    with pytest.raises(RemoteError, match="REMOTE_CREDENTIAL_INJECTION_NOT_AUTHORISED"):
        remote.start(live)
    remote.cfg.credential_mode = "server_env"
    with pytest.raises(RemoteError, match="REMOTE_SERVER_CREDENTIAL_MISSING"):
        remote.start(live)
    remote.cfg.credential_mode = "none"


@needs_sshd
def test_slurm_submission_status_and_cancel(remote, sshd):
    from jevbah_public.engine import RunConfig
    log = sshd / "slurm_calls.txt"
    for name, body in (("sbatch", f'echo "sbatch $*" >> {log}; echo "4242;cluster"'),
                       ("squeue", f'echo "squeue $*" >> {log}; echo PENDING'),
                       ("scancel", f'echo "scancel $*" >> {log}')):
        (sshd / "bin" / name).write_text("#!/bin/sh\n" + body + "\n")
        os.chmod(sshd / "bin" / name, 0o755)
    try:
        remote.info = None
        info = remote.probe()
        assert info["scheduler"]["slurm"] and info["scheduler"]["login_node_likely"]
        heavy = RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=3, candidate_source="SKILLRET_LOCAL")
        with pytest.raises(RemoteError, match="LOGIN_NODE_HEAVY_RUN_REFUSED"):
            remote.start(heavy)
        remote.cfg.scheduler, remote.cfg.time_limit, remote.cfg.partition = "slurm", "0:30:00", "short"
        job = remote.start(RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=3))
        assert job["state"] == "SUBMITTED" and job["start"]["slurm_job_id"] == "4242" and job["process_mode"] == "slurm"
        assert remote.sync(job)["status"]["state"] == "SUBMITTED"
        assert remote.stop(job)["signalled"] == "slurm"
        script = (Path(remote.root) / "jobs" / job["job_id"] / "run.sbatch").read_text()
        assert "agent supervise" in script
        assert "#SBATCH --cpus-per-task=2" in script and "#SBATCH --time=0:30:00" in script and "#SBATCH --partition=short" in script
        calls = log.read_text()
        assert "sbatch --parsable" in calls and "squeue -h -j 4242" in calls and "scancel --signal=TERM --full 4242" in calls
        assert "sudo" not in script and "pkill" not in calls
    finally:
        remote.cfg.scheduler, remote.cfg.time_limit, remote.cfg.partition = "none", "", ""
        for name in ("sbatch", "squeue", "scancel"):
            (sshd / "bin" / name).unlink()
        remote.info = None


@needs_sshd
def test_process_modes_and_a_detached_run_over_ssh(remote, sshd):
    from jevbah_public.engine import RunConfig
    remote.info = None
    res = remote.check_process_modes()
    assert res["persistent_ssh"] == "available" and res["detached"] == "verified" and res["recommended"] == "persistent_ssh"
    assert not list((Path(remote.root) / "diagnostics").glob("capability-*")), "the probe cleans up after itself"
    remote.cfg.process_mode = "detached"
    try:
        job = remote.start(RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=5, candidate_source="SYNTHETIC"))
    finally:
        remote.cfg.process_mode = ""
    assert job["process_mode"] == "detached" and job["start"]["handshake"]["worker_entered"]
    status = _wait(remote, job)
    assert status["state"] == "COMPLETED" and job["state"] == "COMPLETED"


@needs_sshd
def test_a_lost_connection_is_never_resubmitted(remote, sshd):
    from jevbah_public.engine import RunConfig
    job = remote.start(RunConfig(provider_mode="FAKE", experiment_mode="PAPER_REPRODUCTION", round_id="FRESH_1000"))
    t = time.time()
    while "ENGINE_STARTED" not in job.get("milestones", []) and time.time() - t < 120:
        remote.poll(job)
        time.sleep(0.2)
    run = remote.runs[job["job_id"]]
    run.proc.kill()      #the local ssh client dies: the connection is gone
    t = time.time()
    while job["state"] != "DISCONNECTED" and time.time() - t < 30:
        remote.poll(job)
        time.sleep(0.2)
    assert job["state"] == "DISCONNECTED" and "never resubmitted" in job["detail"]
    status = _wait(remote, job, states=("SUBMITTING", "SUBMITTED", "STARTING", "RUNNING", "STOP_REQUESTED", "STOPPING", "DISCONNECTED"))
    assert status["state"] == "STOPPED" and status["stop_reason"] == "CONTROLLER_DISCONNECTED"
    starts = [p for p in (Path(remote.root) / "jobs").iterdir() if p.name == job["job_id"]]
    assert len(starts) == 1
