"""Validated server settings and OpenSSH commands with strict host key checking."""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import os
import platform
import posixpath
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from ..paths import user_data_dir

HOST_RE = re.compile(r"(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*")
USER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,31}")
ALIAS_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
REMOTE_PATH_RE = re.compile(r"(/|~/)[A-Za-z0-9_./+-]*")
PYTHON_RE = re.compile(r"/[A-Za-z0-9_./+-]+|python3(\.\d{1,2})?")
ENV_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
SLURM_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
SLURM_TIME = re.compile(r"(\d{1,2}-)?\d{1,3}(:\d{2}){0,2}")
SLURM_MEM = re.compile(r"\d{1,7}[KMGT]?")
SYSTEM_DIRS = {"/", "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/root", "/run", "/sbin", "/sys", "/usr", "/var",
               "/opt", "/home", "/Users", "/tmp", "/System", "/Library", "/private", "/Applications", "/mnt", "/scratch", "/srv"}
AUTH_METHODS = ("agent", "key", "config", "interactive")
PROCESS_MODES = ("persistent_ssh", "detached", "slurm")
CREDENTIAL_MODES = ("none", "server_env", "session_key")


#reads a length-prefixed script from stdin; nothing is written to disk
BOOT = "import sys;n=int.from_bytes(sys.stdin.buffer.read(8),'big');exec(compile(sys.stdin.buffer.read(n),'<jevbah>','exec'))"


class RemoteError(Exception):
    """Remote operation failed; the message is a short code."""


@dataclass
class ServerConfig:
    hostname: str = ""
    port: int = 22
    username: str = ""
    auth_method: str = "agent"          #agent | key | config | interactive
    key_file: str = ""                  #path only; the key is read by ssh, never by this program
    config_host: str = ""               #host alias in the user's ssh config
    remote_dir: str = ""                #dedicated working directory on the server
    remote_python: str = "python3"
    cpu_threads: int = 2
    device: str = "cpu"                 #cpu | cuda
    gpu_id: int | None = None
    timeout: int = 15
    process_mode: str = ""              #persistent_ssh | detached | slurm; empty follows the scheduler field
    scheduler: str = "none"             #none | slurm
    partition: str = ""
    account: str = ""
    time_limit: str = ""
    memory: str = ""
    gpus: int = 0
    credential_mode: str = "none"       #none | server_env | session_key
    server_env_var: str = "TYPESAFE_API_KEY"
    remote_skillret_dir: str = ""       #existing server copy; default <remote_dir>/data/skillret
    remote_model_dir: str = ""          #existing server copy; default <remote_dir>/data/minilm

    @classmethod
    def from_dict(cls, d: dict) -> "ServerConfig":
        names = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in (d or {}).items() if k in names})
        if not cfg.process_mode:
            #rc4 settings lack a process mode: slurm stays, the rest uses persistent ssh
            cfg.process_mode = cfg.mode
        return cfg

    @property
    def mode(self) -> str:
        """Effective process mode."""
        if self.process_mode:
            return self.process_mode
        return "slurm" if self.scheduler == "slurm" else "persistent_ssh"

    def public_dict(self) -> dict:
        return asdict(self)

    @property
    def target(self) -> str:
        return self.config_host if self.auth_method == "config" else self.hostname

    def validate(self) -> list[str]:
        p = []
        if self.auth_method not in AUTH_METHODS:
            p.append("AUTH_METHOD_UNKNOWN")
        if self.auth_method == "config":
            if not ALIAS_RE.fullmatch(self.config_host or ""):
                p.append("SSH_CONFIG_HOST_INVALID")
        elif not valid_host(self.hostname):
            p.append("HOSTNAME_INVALID")
        if not isinstance(self.port, int) or isinstance(self.port, bool) or not 1 <= self.port <= 65535:
            p.append("PORT_INVALID")
        if self.username and not USER_RE.fullmatch(self.username):
            p.append("USERNAME_INVALID")
        if self.auth_method == "key":
            k = Path(self.key_file).expanduser() if self.key_file else None
            if k is None or not k.is_file():
                p.append("SSH_KEY_FILE_NOT_FOUND")
            elif k.suffix == ".pub":
                p.append("SSH_KEY_FILE_IS_PUBLIC_KEY")
        problem = remote_dir_problem(self.remote_dir)
        if problem:
            p.append(problem)
        if not PYTHON_RE.fullmatch(self.remote_python or "") or ".." in self.remote_python.split("/"):
            p.append("REMOTE_PYTHON_INVALID")
        if not isinstance(self.cpu_threads, int) or not 1 <= self.cpu_threads <= 1024:
            p.append("CPU_THREADS_INVALID")
        if self.device not in ("cpu", "cuda"):
            p.append("DEVICE_INVALID")
        if self.device == "cuda" and (not isinstance(self.gpu_id, int) or not 0 <= self.gpu_id <= 63):
            p.append("GPU_DEVICE_ID_INVALID")
        if not isinstance(self.timeout, int) or not 3 <= self.timeout <= 120:
            p.append("CONNECTION_TIMEOUT_INVALID")
        if self.scheduler not in ("none", "slurm"):
            p.append("SCHEDULER_UNSUPPORTED")
        if self.process_mode and self.process_mode not in PROCESS_MODES:
            p.append("PROCESS_MODE_UNKNOWN")
        elif self.process_mode and (self.process_mode == "slurm") != (self.scheduler == "slurm"):
            p.append("PROCESS_MODE_SCHEDULER_CONFLICT")
        if self.scheduler == "slurm":
            for name, value, rx in (("PARTITION", self.partition, SLURM_NAME), ("ACCOUNT", self.account, SLURM_NAME),
                                    ("TIME_LIMIT", self.time_limit, SLURM_TIME), ("MEMORY", self.memory, SLURM_MEM)):
                if value and not rx.fullmatch(value):
                    p.append(f"SLURM_{name}_INVALID")
            if not self.time_limit:
                p.append("SLURM_TIME_LIMIT_REQUIRED")
            if not isinstance(self.gpus, int) or not 0 <= self.gpus <= 16:
                p.append("SLURM_GPUS_INVALID")
        if self.credential_mode not in CREDENTIAL_MODES:
            p.append("CREDENTIAL_MODE_UNKNOWN")
        if not ENV_RE.fullmatch(self.server_env_var or ""):
            p.append("SERVER_ENV_VAR_INVALID")
        for name, value in (("SKILLRET", self.remote_skillret_dir), ("MODEL", self.remote_model_dir)):
            if value and (not REMOTE_PATH_RE.fullmatch(value) or ".." in value.split("/")):
                p.append(f"REMOTE_{name}_DIR_INVALID")
        return p


def valid_host(host: str) -> bool:
    if not host or host.startswith("-") or len(host) > 253:
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return bool(HOST_RE.fullmatch(host))


def remote_dir_problem(path: str) -> str | None:
    """Reason a remote working directory is refused, or None."""
    if not path or not REMOTE_PATH_RE.fullmatch(path):
        return "REMOTE_DIR_INVALID: absolute or ~/ path; letters, digits and _ . / + - only"
    if ".." in path.split("/"):
        return "REMOTE_DIR_TRAVERSAL"
    norm = posixpath.normpath(path)
    if norm in SYSTEM_DIRS or norm in ("~", "~/") or (norm.startswith("/") and norm.count("/") < 2):
        return "REMOTE_DIR_TOO_BROAD: choose a dedicated folder"
    return None


def fingerprint(key_b64: str) -> str:
    """OpenSSH SHA256 fingerprint of a base64 public key blob."""
    digest = hashlib.sha256(base64.b64decode(key_b64)).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def classify(stderr: str, code: int) -> str:
    t = (stderr or "").lower()
    if "host key verification failed" in t or "remote host identification has changed" in t:
        return "SSH_HOST_KEY_NOT_VERIFIED"
    if "permission denied" in t or "too many authentication failures" in t:
        return "SSH_AUTHENTICATION_FAILED"
    if "could not resolve hostname" in t or "name or service not known" in t:
        return "SSH_HOST_NOT_FOUND"
    if "connection refused" in t:
        return "SSH_CONNECTION_REFUSED"
    if "timed out" in t:
        return "SSH_CONNECTION_TIMEOUT"
    if "no route to host" in t or "network is unreachable" in t:
        return "SSH_HOST_UNREACHABLE"
    if "connection closed" in t or "connection reset" in t or "broken pipe" in t:
        return "SSH_CONNECTION_LOST"
    return "SSH_FAILED" if code == 255 else "REMOTE_COMMAND_FAILED"


def quote_command(argv: list[str]) -> str:
    """One shell-safe command string for the remote login shell."""
    for a in argv:
        if "\n" in a or "\0" in a:
            raise RemoteError("REMOTE_ARGUMENT_INVALID")
    return " ".join(shlex.quote(a) for a in argv)


_CONNECT_LOCK = threading.Lock()


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
        raise RemoteError("CONTROL_DIR_UNSAFE")
    os.chmod(path, 0o700)
    return path


class SSH:
    """Runs commands through the system ssh client; never disables host key checking."""

    def __init__(self, cfg: ServerConfig, *, app_dir=None, ssh_config: str | None = None, user_known_hosts: str | None = None,
                 multiplex: bool | None = None):
        problems = cfg.validate()
        if problems:
            raise RemoteError("SERVER_CONFIG_INVALID: " + ", ".join(problems))
        self.cfg = cfg
        self.app_dir = Path(app_dir) if app_dir else user_data_dir() / "ssh"
        self.known_hosts = self.app_dir / "known_hosts"
        self.ssh_config = ssh_config
        self.user_known_hosts = user_known_hosts
        self.multiplex = (platform.system() != "Windows") if multiplex is None else multiplex
        self.ssh = shutil.which("ssh")
        if not self.ssh:
            raise RemoteError("OPENSSH_CLIENT_NOT_FOUND")

    #command construction
    def _known_hosts_files(self) -> list[str]:
        files = [self.user_known_hosts] if self.user_known_hosts else ["~/.ssh/known_hosts"]
        return files + [str(self.known_hosts)]

    def _control_path(self) -> str:
        base = Path("/tmp") / f"jevbah-{os.getuid()}"
        return str(_private_dir(base) / "%C")

    def options(self, *, batch: bool = True, shared: bool = True) -> list[str]:
        c = self.cfg
        kh = " ".join('"' + f.replace('"', "") + '"' for f in self._known_hosts_files())
        opts = ["-T", "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={kh}",
                "-o", f"ConnectTimeout={c.timeout}", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                "-o", "ForwardAgent=no", "-o", "ForwardX11=no", "-o", "ClearAllForwardings=yes", "-o", "PermitLocalCommand=no",
                "-o", "UpdateHostKeys=no", "-o", "LogLevel=ERROR", "-o", f"BatchMode={'yes' if batch else 'no'}"]
        if self.ssh_config:
            opts = ["-F", self.ssh_config] + opts
        if not shared:
            opts += ["-o", "ControlMaster=no", "-o", "ControlPath=none"]
        elif self.multiplex:
            opts += ["-o", f"ControlPath={self._control_path()}"]
        if c.auth_method == "key":
            opts += ["-i", str(Path(c.key_file).expanduser()), "-o", "IdentitiesOnly=yes"]
        if c.auth_method != "config":
            opts += ["-p", str(c.port)]
            if c.username:
                opts += ["-l", c.username]
        return opts

    def argv(self, remote: list[str] | None, *, batch: bool = True, extra: tuple = (), shared: bool = True) -> list[str]:
        cmd = [self.ssh] + self.options(batch=batch, shared=shared) + list(extra) + ["--", self.cfg.target]
        if remote:
            cmd.append(quote_command(remote))
        return cmd

    def run(self, remote: list[str], *, input: bytes | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run one remote command; raises RemoteError with a short code on ssh failure."""
        try:
            r = subprocess.run(self.argv(remote), input=input, capture_output=True, timeout=timeout,
                               stdin=None if input is not None else subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise RemoteError("SSH_COMMAND_TIMEOUT") from None
        if r.returncode == 255:
            raise RemoteError(classify(r.stderr.decode(errors="replace"), 255))
        return r

    def run_python(self, python: str, script: str, args: list[str], *, stdin_data: bytes = b"", timeout: float | None = None):
        """Run a script with the remote interpreter; the script arrives on stdin, never as a file."""
        payload = len(script.encode()).to_bytes(8, "big") + script.encode() + stdin_data
        return self.run([python, "-I", "-B", "-c", BOOT] + args, input=payload, timeout=timeout)

    def popen(self, remote: list[str]) -> subprocess.Popen:
        """Long-lived remote command with open stdin; the caller reads stdout and stderr on its own threads."""
        return subprocess.Popen(self.argv(remote, shared=self.run_shares_connection), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    @property
    def run_shares_connection(self) -> bool:
        """Only interactive sign-in needs the shared connection, because a new one would ask again."""
        return self.multiplex and self.cfg.auth_method == "interactive"

    def popen_python(self, python: str, script: str, args: list[str]) -> subprocess.Popen:
        """Like run_python, but stdin stays open for further lines."""
        proc = self.popen([python, "-I", "-B", "-c", BOOT] + args)
        proc.stdin.write(len(script.encode()).to_bytes(8, "big") + script.encode())
        proc.stdin.flush()
        return proc

    def effective(self) -> dict:
        """Effective ssh settings for the target (ssh -G; no connection)."""
        r = subprocess.run([self.ssh] + self.options() + ["-G", "--", self.cfg.target], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            raise RemoteError("SSH_CONFIG_UNREADABLE")
        out: dict = {}
        for line in r.stdout.splitlines():
            k, _, v = line.partition(" ")
            out.setdefault(k.lower(), v)
        return out

    #host key verification
    def _host_pattern(self, eff: dict) -> tuple[str, str, int]:
        host = eff.get("hostname", self.cfg.target)
        port = int(eff.get("port", self.cfg.port))
        alias = eff.get("hostkeyalias")
        name = alias if alias and alias != "none" else host
        return host, (name if port == 22 else f"[{name}]:{port}"), port

    def scan_host_keys(self) -> list[dict]:
        """Host keys offered by the configured server (only this host is contacted)."""
        eff = self.effective()
        host, pattern, port = self._host_pattern(eff)
        if not valid_host(host):
            raise RemoteError("HOSTNAME_INVALID")
        scan = shutil.which("ssh-keyscan")
        if not scan:
            raise RemoteError("SSH_KEYSCAN_NOT_FOUND")
        r = subprocess.run([scan, "-p", str(port), "-T", str(self.cfg.timeout), "--", host], capture_output=True, text=True,
                           timeout=self.cfg.timeout + 10)
        keys = []
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and not line.startswith("#"):
                keys.append({"type": parts[1], "key": parts[2], "fingerprint": fingerprint(parts[2]), "pattern": pattern})
        if not keys:
            raise RemoteError("SSH_HOST_KEY_SCAN_FAILED")
        return keys

    def _known_keys(self, pattern: str) -> set[str]:
        keygen = shutil.which("ssh-keygen")
        found = set()
        for f in self._known_hosts_files():
            path = Path(f).expanduser()
            if not path.is_file():
                continue
            r = subprocess.run([keygen, "-F", pattern, "-f", str(path)], capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                parts = line.split()
                if line.startswith("#"):
                    continue
                for i, tok in enumerate(parts[:-1]):
                    if tok.startswith(("ssh-", "ecdsa-", "sk-")):
                        found.add(parts[i + 1])
                        break
        return found

    def host_key_state(self, keys: list[dict] | None = None) -> tuple[str, list[dict]]:
        """known | unknown | changed, with the scanned keys."""
        keys = keys or self.scan_host_keys()
        known = self._known_keys(keys[0]["pattern"])
        if any(k["key"] in known for k in keys):
            return "known", keys
        return ("changed" if known else "unknown"), keys

    def trust(self, keys: list[dict]) -> None:
        """Record host keys the user confirmed, in this program's own known_hosts file."""
        _private_dir(self.app_dir)
        have = set(self.known_hosts.read_text().splitlines()) if self.known_hosts.is_file() else set()
        with open(self.known_hosts, "a", encoding="utf-8") as f:
            for k in keys:
                line = f"{k['pattern']} {k['type']} {k['key']}"
                if line not in have:
                    f.write(line + "\n")
        os.chmod(self.known_hosts, 0o600)

    #persistent connection
    def askpass_env(self) -> dict:
        helper = Path(__file__).with_name("askpass.py")
        script = _private_dir(self.app_dir) / "askpass.sh"
        script.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I {shlex.quote(str(helper))} \"$@\"\n")
        os.chmod(script, 0o700)
        return {**os.environ, "SSH_ASKPASS": str(script), "SSH_ASKPASS_REQUIRE": "force", "DISPLAY": os.environ.get("DISPLAY", ":0")}

    def connect(self) -> float:
        """Open the shared connection, or reuse the open one; returns latency in ms."""
        with _CONNECT_LOCK:
            t0 = time.perf_counter()
            if self.multiplex:
                r = self._check()
                if r.returncode == 0:
                    return 1000 * (time.perf_counter() - t0)
                self._remove_stale_socket(r.stderr)
            interactive = self.cfg.auth_method == "interactive"
            extra = ("-o", "ControlMaster=yes", "-o", "ControlPersist=1800", "-f", "-N") if self.multiplex else ()
            cmd = self.argv(None if self.multiplex else ["true"], batch=not interactive, extra=extra)
            env = self.askpass_env() if interactive else None
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.cfg.timeout + 60, env=env,
                                   stdin=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                raise RemoteError("SSH_CONNECTION_TIMEOUT") from None
            if r.returncode != 0:
                raise RemoteError(classify(r.stderr, r.returncode))
            if self.multiplex and "disabling multiplexing" in r.stderr:
                #another program holds the control socket: this connection is not shared
                raise RemoteError("SSH_SHARED_CONNECTION_UNAVAILABLE")
            return 1000 * (time.perf_counter() - t0)

    def _check(self) -> subprocess.CompletedProcess:
        return subprocess.run(self.argv(None, extra=("-O", "check")), capture_output=True, text=True, timeout=10,
                              stdin=subprocess.DEVNULL)

    def _remove_stale_socket(self, stderr: str) -> None:
        """Removes a control socket whose connection has ended, so a new shared connection can be opened."""
        m = re.search(r"Control socket connect\((.+)\): Connection refused", stderr or "")
        if not m:
            return
        sock = Path(m.group(1))
        try:
            if sock.parent.resolve() == Path(self._control_path()).parent.resolve() and stat.S_ISSOCK(sock.lstat().st_mode):
                sock.unlink()
        except OSError:
            pass

    def connected(self) -> bool:
        return self.multiplex and self._check().returncode == 0

    def disconnect(self) -> None:
        if self.multiplex:
            subprocess.run(self.argv(None, extra=("-O", "exit")), capture_output=True, timeout=10, stdin=subprocess.DEVNULL)
