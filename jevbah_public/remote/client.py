"""Local side of remote execution: probe, deploy, data, and job lifecycle."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import posixpath
import queue
import secrets as pysecrets
import tarfile
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from .. import RELEASE_ROOT, VERSION
from ..environment import server_run_modules
from ..paths import user_data_dir
from ..secrets_store import REDACTOR, find_persisted, redact
from . import lifecycle as L
from .ssh import SSH, RemoteError, ServerConfig, remote_dir_problem

HERE = Path(__file__).resolve().parent
BUNDLE_DIRS = ("jevbah_public", "research_core", "data", "requirements")
BUNDLE_SKIP_DIRS = {".venv", "venv", "__pycache__", ".pytest_cache", ".git", ".vscode", ".idea", "QUARANTINE_SECRET_FOUND",
                    "index_cache", "cache", "downloads"}
BUNDLE_SUFFIXES = {".py", ".txt", ".json", ".csv", ".toml", ".cfg", ".yaml", ".yml", ".gz", ".jsonl", ".sh", ".bat", ""}
BUNDLE_REFUSED = (".env", ".pem", ".key", ".sqlite", ".log", ".lock", ".pyc", "id_rsa", "id_ed25519", "id_ecdsa", "known_hosts")
BUNDLE_FILE_LIMIT = 50 * 2**20
DOWNLOAD_LIMIT = 4 * 2**30
PROTO = "@jevbah "
PROTO_LINE_LIMIT = 2**20
ACCEPT_TIMEOUT = 180            #wait for the server to acknowledge a submission; not a limit on the run
REQUIRED_RESULTS = ("PUBLIC_RUN_SUMMARY.json", "RUN_CONFIG.json", "events.jsonl")
#rc4 job records used lower-case states
LEGACY_STATES = {"start_sent": "SUBMITTING", "start_unconfirmed": "UNKNOWN", "running": "SUBMITTED", "queued": "SUBMITTED",
                 "completed": "COMPLETED", "failed": "FAILED", "stopped": "STOPPED", "unknown": "UNKNOWN"}


def _refused(name: str) -> bool:
    low = name.lower()
    return low.startswith(".env") or low == ".ds_store" or any(t in low for t in BUNDLE_REFUSED)


def bundle_files(root: Path = RELEASE_ROOT) -> dict[str, Path]:
    """Public release files to upload; environments, keys, logs, ledgers and caches are never included."""
    out = {}
    for p in sorted(root.iterdir()):
        if p.is_file() and not p.is_symlink() and (p.suffix in BUNDLE_SUFFIXES or p.name == "README.md") and not _refused(p.name):
            out[p.name] = p
    for top in BUNDLE_DIRS:
        for base, dirs, names in os.walk(root / top):
            dirs[:] = sorted(d for d in dirs if d not in BUNDLE_SKIP_DIRS and not (Path(base) / d).is_symlink())
            for n in sorted(names):
                p = Path(base) / n
                if p.is_file() and not p.is_symlink() and not _refused(n) and p.stat().st_size <= BUNDLE_FILE_LIMIT:
                    out[p.relative_to(root).as_posix()] = p
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_archive(files: dict[str, bytes]) -> bytes:
    """Deterministic tar.gz of in-memory files."""
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for rel in sorted(files):
                info = tarfile.TarInfo(rel)
                info.size, info.mtime, info.mode, info.uid, info.gid = len(files[rel]), 0, 0o644, 0, 0
                tar.addfile(info, io.BytesIO(files[rel]))
    return raw.getvalue()


def build_bundle(root: Path = RELEASE_ROOT) -> tuple[dict, bytes]:
    """Manifest and archive of the sanitized release; refuses if a registered key appears in any file."""
    contents = {rel: p.read_bytes() for rel, p in bundle_files(root).items()}
    needles = [v.encode() for v in REDACTOR.values()]
    for rel, data in contents.items():
        if any(n in data for n in needles):
            raise RemoteError("SECRET_FOUND_IN_UPLOAD: " + rel)
    deploy_manifest = {"version": VERSION, "files": {rel: _sha(d) for rel, d in contents.items()}}
    contents["DEPLOY_MANIFEST.json"] = json.dumps(deploy_manifest, indent=1, sort_keys=True).encode()
    files = {rel: _sha(d) for rel, d in contents.items()}
    release_id = f"{VERSION}-{_sha(json.dumps(files, sort_keys=True).encode())[:12]}"
    return {"release_id": release_id, "files": files}, make_archive(contents)


def _framed(manifest: dict) -> bytes:
    body = json.dumps(manifest).encode()
    return len(body).to_bytes(8, "big") + body


def safe_extract(data: bytes, dest: Path, limit: int = DOWNLOAD_LIMIT) -> list[str]:
    """Extract regular files only, inside dest."""
    dest = dest.resolve()
    names, total = [], 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar:
            name = posixpath.normpath(m.name)
            if name.startswith(("/", "..")) or "/../" in f"/{name}/" or not m.isfile():
                raise RemoteError("UNSAFE_DOWNLOAD_MEMBER")
            total += m.size
            if total > limit:
                raise RemoteError("DOWNLOAD_TOO_LARGE")
            target = (dest / name).resolve()
            if dest not in target.parents:
                raise RemoteError("UNSAFE_DOWNLOAD_MEMBER")
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with open(target, "xb") as f:
                f.write(tar.extractfile(m).read())
            os.chmod(target, 0o600)
            names.append(name)
    return names


def jobs_dir() -> Path:
    d = user_data_dir() / "remote_jobs"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def new_job_id() -> str:
    return time.strftime("%Y%m%dt%H%M%S", time.gmtime()) + "-" + pysecrets.token_hex(4)


class Remote:
    """One configured server; every action is started by the user."""

    def __init__(self, cfg: ServerConfig, ssh: SSH | None = None):
        self.cfg = cfg
        self.ssh = ssh or SSH(cfg)
        self.info: dict | None = None
        self.root: str | None = None
        self.runs: dict[str, PersistentRun] = {}
        self.last_job: dict | None = None

    #probe
    def probe(self) -> dict:
        r = self.ssh.run_python(self.cfg.remote_python, (HERE / "probe_script.py").read_text(), [self.cfg.remote_dir],
                                timeout=self.cfg.timeout + 120)
        if r.returncode != 0:
            raise RemoteError("REMOTE_PYTHON_FAILED")
        info = json.loads(r.stdout.decode().strip().splitlines()[-1])
        root = self.cfg.remote_dir
        if root.startswith("~/"):
            root = posixpath.join(info["home"], root[2:])
        root = posixpath.normpath(root)
        problem = remote_dir_problem(root)
        if problem or root == posixpath.normpath(info["home"]):
            raise RemoteError(problem or "REMOTE_DIR_TOO_BROAD: choose a dedicated folder")
        self.info, self.root = info, root
        return info

    def test_connection(self) -> dict:
        t0 = time.perf_counter()
        info = self.probe()
        info["latency_ms"] = round(1000 * (time.perf_counter() - t0))
        info["execution"] = self.execution_availability(info)
        return info

    def execution_availability(self, info: dict) -> dict:
        w, d, s = info["workdir"], info["deployment"], info["scheduler"]
        problems = []
        if not info["python_ok"]:
            problems.append("REMOTE_PYTHON_NOT_3_10_TO_3_12")
        if w.get("state", "").endswith("(refused)"):
            problems.append("REMOTE_DIR_REFUSED: " + w["state"])
        if self.cfg.cpu_threads > (info.get("cpu_cores") or 1):
            problems.append("CPU_THREADS_EXCEED_SERVER_CORES")
        if self.cfg.device == "cuda" and self.cfg.gpu_id not in [g["index"] for g in info["gpu"]["devices"]]:
            problems.append("GPU_DEVICE_NOT_FOUND")
        if s.get("other_detected"):
            problems.append("SCHEDULER_DETECTED_BUT_UNSUPPORTED: " + ", ".join(s["other_detected"]))
        if self.cfg.mode == "slurm" and not s["slurm"]:
            problems.append("SLURM_NOT_FOUND")
        return {"deployed": bool(d.get("current")), "venv": bool(d.get("venv_python")), "problems": problems,
                "login_node_likely": s["login_node_likely"], "ready": not problems and bool(d.get("current"))}

    def _need(self) -> dict:
        return self.info or self.probe()

    @staticmethod
    def server_missing(info: dict, run_cfg) -> list[str]:
        """Modules the run needs that the server's worker python lacks; empty when the probe could not tell."""
        d = info["deployment"]
        mods = d.get("venv_modules") if d.get("venv_python") else info.get("python_modules")
        if not isinstance(mods, dict):
            return []
        return [m for m in server_run_modules(run_cfg.provider_mode, run_cfg.candidate_source) if not mods.get(m)]

    def python(self) -> str:
        d = self._need()["deployment"]
        return d["venv_python"] or self.cfg.remote_python

    def agent_argv(self, args: list[str]) -> list[str]:
        self._need()
        current = posixpath.join(self.root, "current")
        return ["sh", "-c", 'cd "$1" && shift && exec "$@"', "sh", current, self.python(), "-B", "-E", "-s", "-m",
                "jevbah_public.remote.agent"] + args + ["--root", self.root]

    def agent(self, args: list[str], *, input: bytes | None = None, timeout: float = 120) -> dict:
        r = self.ssh.run(self.agent_argv(args), input=input, timeout=timeout)
        text = r.stdout.decode(errors="replace").strip()
        try:
            return json.loads(text.splitlines()[-1])
        except (ValueError, IndexError):
            raise RemoteError("REMOTE_AGENT_FAILED") from None

    #deployment
    def _receiver(self, args: list[str], payload: bytes, timeout: float = 600) -> dict:
        r = self.ssh.run_python(self.cfg.remote_python, (HERE / "deploy_script.py").read_text(), args, stdin_data=payload,
                                timeout=timeout)
        try:
            return json.loads(r.stdout.decode().strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise RemoteError("REMOTE_DEPLOY_FAILED") from None

    def deploy(self) -> dict:
        """Upload the sanitized release; switch current only after every hash matches."""
        self._need()
        prep = self._receiver(["prepare", self.root], b"")
        if not prep.get("ok"):
            raise RemoteError(prep.get("error") or "REMOTE_PREPARE_FAILED")
        manifest, archive = build_bundle()
        res = self._receiver(["deploy", self.root], _framed(manifest) + archive)
        if not res.get("ok"):
            raise RemoteError(res.get("error") or "REMOTE_DEPLOY_FAILED")
        self.info = None
        res.update(bytes=len(archive))
        return res

    def install_dependencies(self, *, real_data: bool = True) -> dict:
        """Separate venv with the pinned requirements; a new venv is removed again if installing fails."""
        info = self._need()
        venv = posixpath.join(self.root, "venv")
        created = not info["deployment"]["venv_python"]
        if created:
            r = self.ssh.run([self.cfg.remote_python, "-m", "venv", venv], timeout=600)
            if r.returncode != 0:
                self._receiver(["remove-venv", self.root], b"")
                raise RemoteError("REMOTE_VENV_CREATE_FAILED")
        current = posixpath.join(self.root, "current")
        reqs = ["-r", posixpath.join(current, "requirements.txt")]
        if real_data:
            reqs += ["-r", posixpath.join(current, "requirements", "realdata.txt")]
        pip = [posixpath.join(venv, "bin", "python"), "-m", "pip", "install", "--disable-pip-version-check", "--no-input"] + reqs
        r = self.ssh.run(pip, timeout=3600)
        if r.returncode != 0:
            if created:
                self._receiver(["remove-venv", self.root], b"")
            self.info = None
            tail = r.stderr.decode(errors="replace").strip().splitlines()[-1:] or [""]
            raise RemoteError("REMOTE_DEPENDENCY_INSTALL_FAILED: " + tail[0][:160])
        self.info = None
        return {"ok": True, "venv": venv, "created": created}

    def verify(self) -> dict:
        return self.agent(["verify"], timeout=600)

    def update(self) -> dict:
        """Deploy a new release; switch back to the previous one if verification fails."""
        res = self.deploy()
        check = self.verify()
        if not check.get("ok") and res.get("previous"):
            self._receiver(["switch", self.root, res["previous"]], b"")
            raise RemoteError("REMOTE_UPDATE_VERIFY_FAILED_ROLLED_BACK")
        return {**res, "verify": check}

    #data
    def data_paths(self) -> tuple[str, str]:
        self._need()
        sk = self.cfg.remote_skillret_dir or posixpath.join(self.root, "data", "skillret")
        md = self.cfg.remote_model_dir or posixpath.join(self.root, "data", "minilm")
        home = self.info["home"]
        return tuple(posixpath.join(home, p[2:]) if p.startswith("~/") else p for p in (sk, md))

    def data_status(self) -> dict:
        sk, md = self.data_paths()
        return self.agent(["data", "--skillret", sk, "--model", md], timeout=900)

    def data_fetch(self, kind: str, *, confirmed: bool) -> dict:
        """Official pinned download on the server, after the user confirmed it."""
        if not confirmed:
            raise PermissionError("DOWNLOAD_NOT_CONFIRMED")
        sk, md = self.data_paths()
        return self.agent(["data", "--skillret", sk, "--model", md, "--fetch", kind, "--confirmed", "yes"], timeout=7200)

    def data_upload(self, kind: str, local_dir: Path, rels: list[str]) -> dict:
        """Upload a locally verified copy into <remote_dir>/data/<kind>; hashes are checked on the server."""
        self._need()
        contents = {r: (Path(local_dir) / r).read_bytes() for r in rels}
        manifest = {"files": {r: _sha(d) for r, d in contents.items()}}
        res = self._receiver(["upload-data", self.root, kind], _framed(manifest) + make_archive(contents), timeout=7200)
        if not res.get("ok"):
            raise RemoteError(res.get("error") or "REMOTE_DATA_UPLOAD_FAILED")
        return res

    def credential_status(self) -> dict:
        return self.agent(["credential", "--name", self.cfg.server_env_var])

    #process modes
    def capability_file(self) -> Path:
        key = json.dumps([self.cfg.target, self.cfg.port, self.cfg.username, self.cfg.remote_dir])
        d = user_data_dir() / "remote_capabilities"
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        return d / (_sha(key.encode())[:20] + ".json")

    def capabilities(self) -> dict:
        try:
            return json.loads(self.capability_file().read_text())
        except (OSError, ValueError):
            return {}

    def check_process_modes(self, *, detached: bool = True) -> dict:
        """Test which process modes work on this server; nothing is inferred from host name or system alone."""
        info = self._need()
        script = (HERE / "capability_script.py").read_text()
        res = {"checked_utc": _utc(), "target": self.cfg.target, "persistent_ssh": "unavailable", "detached": "unverified",
               "slurm": "available (not verified on a real cluster)" if info["scheduler"]["slurm"] else "unavailable"}
        proc = self.ssh.popen_python(self.cfg.remote_python, script, ["stream"])
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=lambda: [lines.put(x) for x in iter(proc.stdout.readline, b"")] + [lines.put(None)], daemon=True).start()
        threading.Thread(target=lambda: proc.stderr.read(), daemon=True).start()
        got = []
        try:
            for word in ("one", "two"):
                proc.stdin.write(word.encode() + b"\n")
                proc.stdin.flush()
                time.sleep(1.0)
            proc.stdin.write(b"bye\n")
            proc.stdin.flush()
            deadline = time.monotonic() + self.cfg.timeout + 30
            while time.monotonic() < deadline:
                try:
                    raw = lines.get(timeout=1)
                except queue.Empty:
                    continue
                if raw is None:
                    break
                try:
                    got.append(json.loads(raw))
                except ValueError:
                    pass
        except OSError:
            pass
        finally:
            _close(proc)
        pongs = [g for g in got if g.get("type") == "pong"]
        ready = [g for g in got if g.get("type") == "ready"]
        if ready and len(pongs) == 2 and pongs[1]["epoch"] - pongs[0]["epoch"] >= 0.5:
            res["persistent_ssh"] = "available"
        res["evidence"] = ready[0].get("evidence", {}) if ready else {}
        if detached:
            res.update(self._check_detached(script))
        modes = [m for m in ("persistent_ssh", "detached") if res[m] in ("available", "verified")]
        res["restricted"] = res["detached"] == "unsupported"
        res["recommended"] = "persistent_ssh" if res["persistent_ssh"] == "available" else (modes[0] if modes else None)
        path = self.capability_file()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, sort_keys=True))
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        return res

    def _check_detached(self, script: str) -> dict:
        probe = pysecrets.token_hex(6)
        r = self.ssh.run_python(self.cfg.remote_python, script, ["launch", self.root, probe], timeout=self.cfg.timeout + 60)
        try:
            launched = json.loads(r.stdout.decode().strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"detached": "unverified", "detached_detail": "probe did not start"}
        if not launched.get("ok"):
            return {"detached": "unverified", "detached_detail": launched.get("error")}
        time.sleep(4.0)
        r = self.ssh.run_python(self.cfg.remote_python, script, ["check", self.root, probe, str(launched["returned_epoch"])],
                                timeout=self.cfg.timeout + 60)
        try:
            check = json.loads(r.stdout.decode().strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"detached": "unverified", "detached_detail": "check did not answer"}
        detail = (f"probe beat for {check.get('seconds_after_session')} s after its session ended"
                  if check.get("detached") == "verified" else "probe ended with the session that started it")
        return {"detached": check.get("detached", "unverified"), "detached_detail": detail,
                "detached_evidence": check.get("evidence", {})}

    #jobs
    def start(self, run_cfg, *, session_key: str | None = None) -> dict:
        """Submit one run once; the job id is fixed before sending and a lost submission is never resent."""
        self.last_job = None
        cached = self.info
        info = self._need()
        if cached is not None and self.server_missing(info, run_cfg):
            info = self.probe()     #a cached probe may predate an install: read once more, change nothing
        avail = self.execution_availability(info)
        if avail["problems"]:
            raise RemoteError("REMOTE_NOT_READY: " + "; ".join(avail["problems"]))
        if not avail["deployed"]:
            raise RemoteError("REMOTE_NOT_DEPLOYED")
        gone = self.server_missing(info, run_cfg)
        if gone:
            raise RemoteError("REMOTE_DEPENDENCIES_MISSING: " + ", ".join(gone))
        mode = self.cfg.mode
        heavy = run_cfg.candidate_source == "SKILLRET_LOCAL"
        if heavy and avail["login_node_likely"] and mode != "slurm":
            raise RemoteError("LOGIN_NODE_HEAVY_RUN_REFUSED: submit through SLURM")
        if mode == "detached" and self.capabilities().get("detached") != "verified":
            raise RemoteError("DETACHED_MODE_NOT_VERIFIED: run Check Process Modes, or use Persistent SSH")
        live = run_cfg.provider_mode == "LIVE"
        cred = self.cfg.credential_mode if live else "none"
        if live and cred == "none":
            raise RemoteError("REMOTE_CREDENTIAL_NOT_CONFIGURED")
        if live and cred == "session_key" and not session_key:
            raise RemoteError("REMOTE_CREDENTIAL_INJECTION_NOT_AUTHORISED")
        if live and cred == "server_env" and not self.credential_status().get("configured"):
            raise RemoteError("REMOTE_SERVER_CREDENTIAL_MISSING")
        if mode == "slurm" and live and cred == "session_key":
            raise RemoteError("SLURM_SESSION_KEY_UNSUPPORTED")
        sk, md = self.data_paths()
        config = asdict(run_cfg)
        config.update(skillret_dir=sk if heavy else None, model_dir=md if heavy else None, output_dir=None)
        job_id = new_job_id()
        token = pysecrets.token_hex(24)
        request = {"job_id": job_id, "config": config, "cpu_threads": self.cfg.cpu_threads, "device": self.cfg.device,
                   "gpu_id": self.cfg.gpu_id, "credential_mode": cred, "server_env_var": self.cfg.server_env_var,
                   "process_mode": mode, "scheduler": "slurm" if mode == "slurm" else "none", "stop_token": token,
                   "slurm": {k: getattr(self.cfg, k) for k in ("partition", "account", "time_limit", "memory", "gpus")}}
        record = {"job_id": job_id, "root": self.root, "target": self.cfg.target, "offset": 0, "state": "SUBMITTING",
                  "process_mode": mode, "stop_token": token, "provider_mode": run_cfg.provider_mode,
                  "candidate_source": run_cfg.candidate_source, "experiment_mode": run_cfg.experiment_mode,
                  "round_id": run_cfg.round_id, "credential_mode": cred, "started_utc": _utc(), "milestones": [],
                  "sync_errors": []}
        self.save_job(record)
        self.last_job = record
        if session_key and live and cred == "session_key":
            request["session_key"] = session_key
        payload = json.dumps(request).encode() + b"\n"
        request.pop("session_key", None)
        try:
            if mode == "persistent_ssh":
                return self._start_persistent(record, payload)
            try:
                res = self.agent(["start"], input=payload, timeout=120)
            except RemoteError as exc:
                #the start may have reached the server: never resend
                _advance(record, "UNKNOWN", "submission not confirmed: " + str(exc))
                record["error"] = "START_UNCONFIRMED: " + str(exc)
                self.save_job(record)
                raise
            record["start"] = res
            if not res.get("ok"):
                _advance(record, "FAILED", res.get("error"))
                self.save_job(record)
                raise RemoteError(res.get("error") or "REMOTE_START_FAILED")
            _advance(record, res.get("state") if res.get("state") in L.STATES else "SUBMITTED")
            self.save_job(record)
            return record
        finally:
            payload = b""

    def _start_persistent(self, record: dict, payload: bytes) -> dict:
        try:
            proc = self.ssh.popen(self.agent_argv(["run"]))
        except OSError as exc:
            _advance(record, "FAILED", "ssh could not be started: " + type(exc).__name__)
            self.save_job(record)
            raise RemoteError("SSH_NOT_STARTED") from None
        run = PersistentRun(proc, record["job_id"])
        if not run.send(payload):
            run.close()
        payload = b""
        ok = run.wait_accepted(ACCEPT_TIMEOUT)
        if ok:
            self.runs[record["job_id"]] = run
            record["accepted"] = True
            _advance(record, "SUBMITTED")
            self.save_job(record)
            return record
        refusal = run.refusal()
        if refusal and not run.alive:
            #the server answered with a refusal: nothing was started
            _advance(record, "FAILED", refusal.get("error"))
            record["start"] = refusal
            self.save_job(record)
            raise RemoteError(refusal.get("error") or "REMOTE_START_FAILED")
        code = run.error_code()
        if run.alive:
            run.close()
        _advance(record, "UNKNOWN", "submission not confirmed; it is never resent automatically")
        record["error"] = "START_UNCONFIRMED: " + code
        record["diagnostics"] = run.diagnostic_tail()
        self.save_job(record)
        raise RemoteError("START_UNCONFIRMED: " + code)

    def poll(self, record: dict) -> list[dict]:
        """Messages from a persistent run since the last call; updates the record's canonical state."""
        run = self.runs.get(record["job_id"])
        if run is None:
            return []
        msgs = run.drain()
        for m in msgs:
            kind = m.get("type")
            if kind == "milestone" and m.get("name") in L.MILESTONES:
                names = record.setdefault("milestones", [])
                if m["name"] not in names:
                    names.append(m["name"])
                if record.get("state") in ("SUBMITTING", "SUBMITTED", "STARTING"):
                    _advance(record, L.state_for_milestone(L.last_milestone(names)))
            elif kind == "heartbeat":
                record["heartbeat_utc"] = m.get("heartbeat_utc")
                if m.get("state") in ("STARTING", "RUNNING", "STOPPING"):
                    _advance(record, m["state"])
            elif kind == "stopping":
                _advance(record, "STOPPING", m.get("reason"))
            elif kind == "exit":
                record["exit"] = _exit_summary(m)
                if m.get("run_id"):
                    record["run_id"] = m["run_id"]
                _advance(record, m.get("state") if m.get("state") in L.TERMINAL else "FAILED", m.get("detail") or m.get("status"))
        if run.finished and not run.alive and run.drained:
            self.runs.pop(record["job_id"], None)
            if record.get("state") not in L.TERMINAL:
                _advance(record, "DISCONNECTED", "connection ended before the server reported an outcome "
                                                 f"({run.error_code()}); the run is never resubmitted")
                record["diagnostics"] = run.diagnostic_tail()
        if msgs or record.get("state") == "DISCONNECTED":
            self.save_job(record)
        return msgs

    def connected_run(self, record: dict) -> bool:
        run = self.runs.get(record.get("job_id"))
        return bool(run and run.alive)

    @staticmethod
    def save_job(record: dict) -> None:
        path = jobs_dir() / f"{record['job_id']}.json"
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(record, indent=1, sort_keys=True, default=str))
        os.replace(tmp, path)

    @staticmethod
    def load_job(job_id: str) -> dict:
        record = json.loads((jobs_dir() / f"{job_id}.json").read_text())
        record["state"] = LEGACY_STATES.get(record.get("state"), record.get("state") or "UNKNOWN")
        if record["state"] not in L.STATES:
            record["state"] = "UNKNOWN"
        record.setdefault("process_mode", "legacy-detached")
        return record

    def status(self, record: dict) -> dict:
        res = self.agent(["status", "--job", record["job_id"]])
        if not res.get("ok"):
            raise RemoteError(res.get("error") or "REMOTE_STATUS_FAILED")
        self._apply_server_state(record, res)
        self.save_job(record)
        return res

    def _apply_server_state(self, record: dict, st: dict) -> None:
        state = st.get("state")
        if state not in L.STATES:
            state = "UNKNOWN"
        if self.connected_run(record) and state == "UNKNOWN":
            return  #the live channel is the better source while it is open
        if st.get("run_id"):
            record["run_id"] = st["run_id"]
        if state in L.TERMINAL:
            record["exit"] = _exit_summary(st)
        _advance(record, state, st.get("detail") or (st.get("status") if state in L.TERMINAL else None))

    def sync(self, record: dict, sink=None, mirror: Path | None = None) -> dict:
        """New events since the saved offset (none are re-delivered) and the job state."""
        self.poll(record)
        res = self.agent(["sync", "--job", record["job_id"], "--offset", str(record.get("offset", 0))])
        if not res.get("ok"):
            raise RemoteError(res.get("error") or "REMOTE_SYNC_FAILED")
        if res.get("job_id", record["job_id"]) != record["job_id"]:
            raise RemoteError("SYNC_JOB_MISMATCH")
        offset = int(record.get("offset", 0))
        if not isinstance(res.get("offset"), int) or res["offset"] < offset:
            raise RemoteError("SYNC_OFFSET_INVALID")
        st = res["status"]
        run_id = st.get("run_id") or record.get("run_id")
        errors = record.setdefault("sync_errors", [])
        events, foreign = [], 0
        for line in res["events"].splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                errors.append({"offset": offset, "error": "MALFORMED_EVENT", "bytes": len(line)})
                continue
            if not isinstance(e, dict):
                errors.append({"offset": offset, "error": "EVENT_NOT_AN_OBJECT"})
                continue
            if run_id and e.get("run_id") and e["run_id"] != run_id:
                foreign += 1
                continue
            events.append(e)
        if res.get("oversize"):
            errors.append({"offset": res["oversize"].get("offset"), "error": "EVENT_LINE_TOO_LARGE", "bytes": res["oversize"].get("bytes")})
        if foreign:
            errors.append({"offset": offset, "error": "FOREIGN_RUN_EVENTS", "count": foreign})
        del errors[:-50]
        if mirror and res["events"]:
            mirror.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with open(mirror, "a", encoding="utf-8") as f:
                f.write(res["events"])
        for e in events:
            if sink:
                sink(e)
        record["offset"] = res["offset"]
        record["status"] = st
        self._apply_server_state(record, st)
        self.save_job(record)
        return {"status": st, "events": len(events), "more": res.get("more"), "state": record["state"], "foreign": foreign}

    def stop(self, record: dict) -> dict:
        """Cooperative, job-scoped stop with the job's own token; no process outside the job is signalled."""
        token = record.get("stop_token")
        if not token:
            #rc4 jobs carry no token: nothing is signalled
            return {"ok": False, "error": "STOP_UNSUPPORTED_FOR_THIS_JOB"}
        run = self.runs.get(record["job_id"])
        delivered = []
        if run and run.alive and run.send(f"stop {token}\n".encode()):
            delivered.append("control")
        res = self.agent(["stop", "--job", record["job_id"]], input=token.encode() + b"\n")
        if res.get("requested"):
            delivered.append(res.get("delivered") or "file")
        if delivered and record.get("state") not in L.TERMINAL:
            _advance(record, "STOP_REQUESTED")
            self.save_job(record)
        res = dict(res)
        if delivered:
            res.update(ok=True, delivered="+".join(delivered))
        return res

    def disconnect(self, record: dict) -> None:
        """Close a persistent run's connection; the server ends that run."""
        run = self.runs.get(record.get("job_id"))
        if run:
            run.close()

    def download(self, record: dict, local_root: Path) -> Path:
        """Fetch the run folder and check it against the server's manifest; files are never rewritten."""
        self._need()
        base = Path(local_root).expanduser()
        name = f"remote-{record['job_id']}"
        dest = base / name
        if any((base / (name + s)).exists() for s in ("", ".QUARANTINED", ".REJECTED")):
            raise RemoteError("DOWNLOAD_FOLDER_EXISTS")
        r = self.ssh.run(self.agent_argv(["pack", "--job", record["job_id"]]), timeout=3600)
        if r.returncode != 0 or not r.stdout:
            raise RemoteError("REMOTE_DOWNLOAD_FAILED")
        staging = base / f".{name}.partial-{pysecrets.token_hex(4)}"
        staging.mkdir(mode=0o700, parents=True, exist_ok=False)
        guard = {"files_checked": 0, "failed": [], "integrity": [], "secrets": [], "archive_sha256": _sha(r.stdout)}
        try:
            names = safe_extract(r.stdout, staging)
        except RemoteError as exc:
            guard["integrity"].append(str(exc))
            names = []
        guard["files_checked"] = len(names)
        guard["integrity"] += verify_download(staging, record, names)
        guard["secrets"] = find_persisted(staging)
        guard["failed"] = [f"{n}: SECRET_FOUND" for n in guard["secrets"]] + guard["integrity"]
        summary = _read_json(staging / str(record.get("run_id") or "") / "PUBLIC_RUN_SUMMARY.json") if record.get("run_id") else None
        if summary:
            guard["reconciled"] = summary.get("reconciled")
            guard["real_paid_requests"] = summary.get("real_paid_requests")
            if record.get("provider_mode") == "FAKE" and summary.get("real_paid_requests") not in (0, None):
                guard["integrity"].append("FAKE_RUN_REPORTS_PAID_REQUESTS")
                guard["failed"].append("FAKE_RUN_REPORTS_PAID_REQUESTS")
        if guard["secrets"]:
            final, code = base / (name + ".QUARANTINED"), "SECRET_FOUND_IN_DOWNLOAD"
        elif guard["integrity"]:
            final, code = base / (name + ".REJECTED"), "DOWNLOAD_INTEGRITY_FAILED"
        else:
            final, code = dest, None
        os.replace(staging, final)
        record.update(downloaded_to=str(final), download_guard=guard)
        self.save_job(record)
        if code:
            raise RemoteError(code + ": " + "; ".join(guard["failed"][:5]))
        return dest


def verify_download(folder: Path, record: dict, names: list[str]) -> list[str]:
    """Problems with a downloaded run folder: manifest, hashes and required result files."""
    problems = []
    manifest = _read_json(folder / "RESULT_MANIFEST.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        return ["RESULT_MANIFEST_MISSING"]
    if manifest.get("job_id") != record["job_id"]:
        problems.append("RESULT_MANIFEST_JOB_MISMATCH")
    run_id = manifest.get("run_id")
    if record.get("run_id") and run_id != record["run_id"]:
        problems.append("RESULT_MANIFEST_RUN_MISMATCH")
    listed = set(manifest["files"])
    present = set(names) - {"RESULT_MANIFEST.json"}
    for rel in sorted(listed - present):
        problems.append(f"{rel}: MISSING")
    for rel in sorted(present - listed):
        problems.append(f"{rel}: NOT_IN_MANIFEST")
    for rel in sorted(listed & present):
        h = hashlib.sha256()
        with open(folder / rel, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        if h.hexdigest() != manifest["files"][rel].get("sha256"):
            problems.append(f"{rel}: HASH_MISMATCH")
    for req in REQUIRED_RESULTS:
        if f"{run_id}/{req}" not in present:
            problems.append(f"{run_id}/{req}: REQUIRED_RESULT_MISSING")
    return problems


class PersistentRun:
    """One run on its own connection; stdout and stderr are read on their own threads."""

    def __init__(self, proc, job_id: str):
        self.proc = proc
        self.job_id = job_id
        self.messages: queue.Queue = queue.Queue()
        self.diagnostics: deque = deque(maxlen=200)
        self.replies: deque = deque(maxlen=20)
        self.accepted = threading.Event()
        self.closed = threading.Event()
        self.malformed = 0
        self.foreign = 0
        self._lock = threading.Lock()
        self._pending = 0
        self._readers = [threading.Thread(target=self._read_out, daemon=True), threading.Thread(target=self._read_err, daemon=True)]
        for t in self._readers:
            t.start()

    def _read_out(self) -> None:
        try:
            for raw in iter(lambda: self.proc.stdout.readline(PROTO_LINE_LIMIT), b""):
                text = raw.decode("utf-8", "replace").rstrip("\n")
                if not text.startswith(PROTO):
                    self.replies.append(redact(text)[:2000])
                    continue
                try:
                    msg = json.loads(text[len(PROTO):])
                except ValueError:
                    self.malformed += 1
                    self.diagnostics.append("malformed protocol line")
                    continue
                if not isinstance(msg, dict) or msg.get("job_id", self.job_id) != self.job_id:
                    self.foreign += 1
                    continue
                if msg.get("type") == "accepted":
                    self.accepted.set()
                with self._lock:
                    self._pending += 1
                self.messages.put(msg)
        except (OSError, ValueError):
            pass
        finally:
            self.closed.set()

    def _read_err(self) -> None:
        try:
            for raw in iter(lambda: self.proc.stderr.readline(65536), b""):
                self.diagnostics.append(redact(raw.decode("utf-8", "replace").rstrip())[:500])
        except (OSError, ValueError):
            pass

    def send(self, data: bytes) -> bool:
        try:
            with self._lock:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def wait_accepted(self, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.accepted.wait(0.2):
                return True
            if self.closed.is_set():
                return self.accepted.is_set()
        return self.accepted.is_set()

    def drain(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self.messages.get_nowait())
            except queue.Empty:
                break
        with self._lock:
            self._pending -= len(out)
        return out

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    @property
    def finished(self) -> bool:
        return self.closed.is_set()

    @property
    def drained(self) -> bool:
        return self.messages.empty()

    def refusal(self) -> dict | None:
        self.closed.wait(5)
        for text in reversed(self.replies):
            try:
                body = json.loads(text)
            except ValueError:
                continue
            if isinstance(body, dict) and body.get("ok") is False:
                return body
        return None

    def error_code(self) -> str:
        rc = self.proc.poll()
        text = "\n".join(self.diagnostics)
        if rc == 255:
            return S_classify(text)
        if rc is None:
            return "NO_ACKNOWLEDGEMENT"
        return f"REMOTE_EXIT_{rc}"

    def diagnostic_tail(self) -> list[str]:
        return list(self.diagnostics)[-20:]

    def close(self) -> None:
        """Close stdin (the server ends the run cooperatively), then wait briefly for ssh to exit."""
        _close(self.proc)


def S_classify(text: str) -> str:
    from .ssh import classify
    return classify(text, 255)


def _close(proc) -> None:
    try:
        proc.stdin.close()
    except (OSError, ValueError):
        pass
    try:
        proc.wait(timeout=15)
    except Exception:  # noqa: BLE001
        proc.terminate()        #the local ssh client only
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()


def _advance(record: dict, new: str, detail: str | None = None) -> bool:
    """Apply a permitted transition to a job record; refused ones are recorded, never applied."""
    old = LEGACY_STATES.get(record.get("state"), record.get("state") or "CREATED")
    if old not in L.STATES:
        old = "UNKNOWN"
    record["state"] = old
    if not L.allowed(old, new):
        refused = record.setdefault("refused_transitions", [])
        refused.append(f"{old}->{new}")
        del refused[:-20]
        return False
    record["state"] = new
    if detail is not None and new != old:
        record["detail"] = redact(str(detail))[:300]
    elif new != old:
        record.pop("detail", None)
    return True


def _exit_summary(m: dict) -> dict:
    keys = ("state", "status", "run_id", "returncode", "signal", "stop_reason", "last_milestone", "error_type", "error", "detail",
            "reconciled", "real_paid_requests", "finished_utc", "log_tail", "traceback")
    return {k: redact(m[k]) if isinstance(m.get(k), str) else m.get(k) for k in keys if k in m}


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
