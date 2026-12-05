"""Server Configuration page: SSH settings, host key confirmation, deployment and remote data."""
from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .. import TITLE, VERSION
from ..remote import lifecycle as L
from ..remote.ssh import ServerConfig
from ..secrets_store import redact

SERVER_FORM = (
    ("hostname", "Hostname / IP", "entry"), ("port", "SSH Port", "int"), ("username", "Username", "entry"),
    ("auth_method", "Authentication", ("agent", "key", "config", "interactive")), ("key_file", "SSH Key File", "file"),
    ("config_host", "SSH Config Host", "entry"), ("remote_dir", "Remote Working Directory", "entry"),
    ("remote_python", "Remote Python", "entry"), ("cpu_threads", "CPU Threads", "int"), ("device", "Device", ("cpu", "cuda")),
    ("gpu_id", "GPU Device ID", "int?"), ("timeout", "Connection Timeout (s)", "int"),
    ("credential_mode", "Remote API Credential", ("none", "server_env", "session_key")),
    ("server_env_var", "Server Variable Name", "entry"), ("remote_skillret_dir", "Remote SkillRet Folder", "entry"),
    ("remote_model_dir", "Remote Model Folder", "entry"),
    ("partition", "SLURM Partition", "entry"), ("account", "SLURM Account", "entry"),
    ("time_limit", "SLURM Time Limit", "entry"), ("memory", "SLURM Memory", "entry"), ("gpus", "SLURM GPUs", "int"),
)
SLURM_FIELDS = ("partition", "account", "time_limit", "memory", "gpus")
MODE_HELP = {
    "persistent_ssh": "The run lives inside one SSH connection that this app keeps open. Works where the server ends "
                      "every process when a session closes. Closing the app or losing the connection stops the run.",
    "detached": "The run continues after the session ends. Allowed only after Check Process Modes verified that this "
                "server keeps such processes alive.",
    "slurm": "Submitted with sbatch using the SLURM fields below. Tested with stub commands only.",
}
#short codes in error messages and what the user can do about them
HINTS = (
    ("START_UNCONFIRMED", "The submission may have reached the server. It is never resent automatically. "
                          "Press Refresh on the Live Monitor to ask the server for its state."),
    ("DETACHED_MODE_NOT_VERIFIED", "Run Check Process Modes on Server Configuration, or choose Persistent SSH."),
    ("LOGIN_NODE_HEAVY_RUN_REFUSED", "Choose the SLURM process mode, or use Synthetic candidates."),
    ("REMOTE_NOT_DEPLOYED", "Deploy the release first (Server Configuration, Deploy)."),
    ("REMOTE_DEPENDENCIES_MISSING", "The server's Python lacks these packages. Press Install Dependencies on Server "
                                    "Configuration (with real data for SkillRet), then Test Connection. Nothing was submitted."),
    ("ModuleNotFoundError", "A package is missing on this computer. Run ./install.sh (Windows: install.bat), then start "
                            "the app with ./launch.sh (launch.bat)."),
    ("REMOTE_NOT_READY", "Server Configuration, Test Connection lists the problems."),
    ("SSH_HOST_KEY_NOT_VERIFIED", "Confirm the server's host key with Test Connection; a changed key is never accepted."),
    ("SSH_AUTHENTICATION_FAILED", "Check the user name and the SSH key or agent."),
    ("SSH_CONNECTION", "Check the network and the host name, then press Refresh. Runs are never sent twice."),
    ("JOB_ALREADY_EXISTS", "This job id was already used on the server; nothing was started twice."),
    ("SECRET_FOUND_IN_DOWNLOAD", "The download was set aside unchanged (.QUARANTINED); no file was rewritten."),
    ("DOWNLOAD_INTEGRITY_FAILED", "The download did not match the server's manifest and was set aside (.REJECTED)."),
    ("DOWNLOAD_FOLDER_EXISTS", "An earlier download of this job exists; it is never overwritten."),
    ("STOP_UNSUPPORTED_FOR_THIS_JOB", "This job has no stop token (created by an older version); nothing was signalled."),
    ("WORKER_NOT_REACHABLE", "No heartbeat from the run; it may already have ended. Press Refresh."),
    ("REMOTE_CREDENTIAL", "Choose a Remote API Credential on Server Configuration; Fake runs need none."),
)


def actionable(text: str) -> str:
    """Error text with a short next step when one is known."""
    for code, hint in HINTS:
        if code in str(text):
            return f"{text}\n\nWhat to do: {hint}"
    return str(text)
CREDENTIAL_TEXT = {"none": "None (Fake runs only)", "server_env": "Server environment variable (preferred)",
                   "session_key": "This session's key, sent per run with consent"}


def _gib(x) -> str:
    return f"{x / 2**30:.1f} GiB" if isinstance(x, (int, float)) else "unknown"


class ServerPage:
    """Mixin for App."""

    def _server_vars(self):
        stored = self.settings.get("server") or {}
        saved = {**ServerConfig().public_dict(), **stored}
        #no saved process mode: slurm stays slurm, the rest uses persistent ssh
        saved["process_mode"] = ServerConfig.from_dict(saved).mode
        self.process_mode_note = ("" if stored.get("process_mode") or not stored else
                                  f"Set automatically from earlier settings: {L.MODE_TEXT[saved['process_mode']]}")
        self.v_exec = tk.StringVar(value=self.settings.get("execution_mode") or "LOCAL")
        self.sv = {k: tk.StringVar(value="" if saved.get(k) is None else str(saved.get(k))) for k, _, _ in SERVER_FORM}
        self.sv["process_mode"] = tk.StringVar(value=saved["process_mode"])
        self.remote = None
        self.remote_info = None
        self.remote_job = None
        self.remote_state = "Not connected"

    def server_config(self) -> ServerConfig:
        d = {}
        for key, label, kind in SERVER_FORM:
            v = self.sv[key].get().strip()
            if kind in ("int", "int?"):
                if not v and kind == "int?":
                    d[key] = None
                    continue
                try:
                    d[key] = int(v)
                except ValueError:
                    raise ValueError(f"{label}: whole number required") from None
            else:
                d[key] = v
        d["process_mode"] = self.sv["process_mode"].get() or "persistent_ssh"
        d["scheduler"] = "slurm" if d["process_mode"] == "slurm" else "none"
        return ServerConfig.from_dict(d)

    def _server_dict(self) -> dict:
        try:
            return self.server_config().public_dict()
        except ValueError:
            return {k: self.sv[k].get() for k in self.sv}

    def _page_server_configuration(self, f):
        self._title(f, "Server Configuration", "Optional. Runs stay local unless Remote Execution is selected. "
                    "Only the server entered here is contacted; host keys are always verified.")
        m = self._section(f, "Execution Mode")
        tk.Radiobutton(m, text="Local (this computer)", value="LOCAL", variable=self.v_exec).pack(side="left")
        tk.Radiobutton(m, text="Remote Execution (SSH)", value="REMOTE", variable=self.v_exec).pack(side="left", padx=12)
        pm = self._section(f, "Process Mode")
        for mode in L.PROCESS_MODES:
            row = tk.Frame(pm)
            row.pack(fill="x", pady=1)
            tk.Radiobutton(row, text=L.MODE_TEXT[mode], value=mode, variable=self.sv["process_mode"], width=16, anchor="w",
                           command=self._mode_changed).pack(side="left", anchor="n")
            tk.Label(row, text=MODE_HELP[mode], anchor="w", justify="left", wraplength=450).pack(side="left", fill="x")
        row = tk.Frame(pm)
        row.pack(fill="x", pady=(4, 0))
        tk.Button(row, text="Check Process Modes", command=self.check_process_modes).pack(side="left", anchor="n")
        self.mode_status = tk.Label(row, text=self.process_mode_note or "Process modes not checked on this server yet.",
                                    anchor="w", justify="left", wraplength=430)
        self.mode_status.pack(side="left", padx=8, fill="x")
        form = self._section(f, "Server")
        self._slurm_widgets = []
        for i, (key, label, kind) in enumerate(SERVER_FORM):
            row, col = divmod(i, 2)
            tk.Label(form, text=label, anchor="w", width=18).grid(row=row, column=2 * col, sticky="w", pady=1)
            if isinstance(kind, tuple):
                w = ttk.Combobox(form, textvariable=self.sv[key], values=kind, width=13, state="readonly")
            elif kind == "file":
                w = tk.Frame(form)
                tk.Entry(w, textvariable=self.sv[key], width=12).pack(side="left")
                tk.Button(w, text="…", command=lambda v=self.sv[key]: self._choose_file(v)).pack(side="left")
            else:
                w = tk.Entry(form, textvariable=self.sv[key], width=15)
            w.grid(row=row, column=2 * col + 1, sticky="w", padx=(0, 10), pady=1)
            if key in SLURM_FIELDS:
                self._slurm_widgets.append(w)
        self._mode_changed()
        acts = tk.Frame(f)
        acts.pack(fill="x", padx=22, pady=(6, 0))
        for text, cmd in (("Test Connection", self.test_connection), ("Connect", self.connect_server),
                          ("Disconnect", self.disconnect_server), ("Refresh Resources", self.refresh_resources)):
            tk.Button(acts, text=text, command=cmd).pack(side="left", padx=(0, 6))
        dep = tk.Frame(f)
        dep.pack(fill="x", padx=22, pady=(4, 0))
        tk.Label(dep, text="Deployment:").pack(side="left")
        for text, cmd in (("Check Environment", self.remote_check), ("Deploy", self.remote_deploy),
                          ("Install Dependencies", self.remote_install), ("Verify", self.remote_verify), ("Update", self.remote_update)):
            tk.Button(dep, text=text, command=cmd).pack(side="left", padx=(6, 0))
        data = tk.Frame(f)
        data.pack(fill="x", padx=22, pady=(4, 0))
        tk.Label(data, text="Remote Data:").pack(side="left")
        for text, cmd in (("Check", self.remote_data_check), ("Upload Local Copies", self.remote_data_upload)):
            tk.Button(data, text=text, command=cmd).pack(side="left", padx=(6, 0))
        data2 = tk.Frame(f)
        data2.pack(fill="x", padx=22, pady=(4, 0))
        tk.Label(data2, text="On the server:").pack(side="left")
        for text, cmd in (("Download SkillRet", lambda: self.remote_data_fetch("skillret")),
                          ("Download Model", lambda: self.remote_data_fetch("model"))):
            tk.Button(data2, text=text, command=cmd).pack(side="left", padx=(6, 0))
        self.server_status = self._status_list(f, 11)
        self._write_status(self.server_status, [("info", "Server", "Not connected"), ("info", "Execution Mode", "Local")])

    def _mode_changed(self):
        slurm = self.sv["process_mode"].get() == "slurm"
        for w in self._slurm_widgets:
            try:
                w.configure(state=("readonly" if isinstance(w, ttk.Combobox) else "normal") if slurm else "disabled")
            except tk.TclError:
                pass
        self.update_nav_status() if hasattr(self, "nav_status") else None

    def check_process_modes(self):
        r = self._remote()
        if r:
            self._host_key_then(r, lambda: self._remote_call("Process Modes", r.check_process_modes, self._show_modes))

    def _show_modes(self, res):
        rows = [("ok" if res["persistent_ssh"] == "available" else "fail", "Persistent SSH", res["persistent_ssh"]),
                ("ok" if res["detached"] == "verified" else "warn", "Detached Process",
                 res["detached"] + (f" — {res['detached_detail']}" if res.get("detached_detail") else "")),
                ("info", "SLURM", res["slurm"]),
                ("warn" if res.get("restricted") else "info", "Server Restrictions",
                 "processes end with their session (restricted)" if res.get("restricted") else "none detected"),
                ("info", "Recommended", L.MODE_TEXT.get(res.get("recommended"), "none available"))]
        ev = res.get("evidence") or {}
        if ev.get("pid1_command"):
            rows.append(("info", "Session Evidence", f"pid 1 is {ev['pid1_command']}" +
                         (", dies with its parent" if ev.get("pid1_dies_with_parent") else "") +
                         (", own pid namespace" if ev.get("pid1_unshares_pid") else "")))
        self._write_status(self.server_status, rows)
        chosen = self.sv["process_mode"].get()
        self.mode_status.configure(text=f"Checked {res['checked_utc']}: recommended {L.MODE_TEXT.get(res.get('recommended'), 'none')}"
                                        f"; selected {L.MODE_TEXT.get(chosen, chosen)}.")

    def _choose_file(self, var):
        path = filedialog.askopenfilename(initialdir=str(Path.home() / ".ssh"))
        if path:
            var.set(path)

    #remote object for the current settings
    def _remote(self, *, quiet=False):
        from ..remote.client import Remote
        from ..remote.ssh import RemoteError
        try:
            cfg = self.server_config()
            problems = cfg.validate()
            if problems:
                raise ValueError(", ".join(problems))
            if self.remote is None or self.remote.cfg != cfg:
                self.remote = Remote(cfg)
                self.remote_info = None
            return self.remote
        except (ValueError, RemoteError) as exc:
            if not quiet:
                messagebox.showerror("Server Configuration", str(exc))
            return None

    def _server_rows(self, info: dict) -> list:
        g, w, d, s = info["gpu"], info["workdir"], info["deployment"], info["scheduler"]
        ex = info.get("execution") or {}
        gpu = "; ".join(f"{x['index']}: {x['name']}" for x in g["devices"]) or g["detail"]
        vram = "; ".join(f"{x['memory_used_mib']}/{x['memory_total_mib']} MiB" for x in g["devices"]) or "n/a"
        mods = d.get("venv_modules") or {}
        deps = "not installed" if not d.get("venv_python") else ("complete" if mods and all(mods.get(m) for m in (
            "numpy", "scipy", "sklearn", "yaml", "filelock")) else "incomplete")
        sched = "SLURM" if s["slurm"] else "none"
        if s.get("other_detected"):
            sched += " (also detected, unsupported: " + ", ".join(s["other_detected"]) + ")"
        if s["login_node_likely"]:
            sched += " — login node: heavy runs go through SLURM"
        rows = [("ok", "Status", "Connected"), ("info", "Latency", f"{info.get('latency_ms', '?')} ms"),
                ("info", "Hostname / OS", f"{info['hostname']} / {info['os']} ({info['machine']})"),
                ("ok" if info["python_ok"] else "fail", "Python", info["python"]),
                ("info", "CPU Cores / RAM", f"{info['cpu_cores']} / {_gib(info['ram_total_bytes'])}"),
                ("info", "Disk Free (work dir)", _gib(w.get("disk_free_bytes"))),
                ("info", "GPU", gpu), ("info", "CUDA (driver) / VRAM", f"{g.get('cuda_driver_version') or 'n/a'} / {vram}"),
                ("ok" if not w.get("state", "").endswith("(refused)") else "fail", "Working Directory", w.get("state", "?")),
                ("ok" if d.get("current") else "info", "Deployment", "deployed" if d.get("current") else "not deployed"),
                ("ok" if deps == "complete" else "info", "Dependencies", deps), ("info", "Scheduler", sched),
                ("ok" if ex.get("ready") else "warn", "Execution",
                 "available" if ex.get("ready") else "; ".join(ex.get("problems") or ["deploy first"]))]
        if self.sv["device"].get() == "cuda":
            rows.append(("warn", "Device", "the frozen MiniLM encoder runs on CPU; the GPU is reserved but not used"))
        return rows

    def _host_key_then(self, remote, then):
        """Verify the host key; unknown keys need the user's confirmation, changed keys are refused."""
        self._write_status(self.server_status, [("run", "Server", "checking host key…")])

        def done(res):
            state, keys = res
            if state == "changed":
                self._write_status(self.server_status, [("fail", "Host Key", "CHANGED — connection refused")])
                messagebox.showerror("Host key changed", "The server's host key does not match the recorded key. "
                                     "Nothing was sent. Verify the server with its administrator.")
                return
            if state == "unknown":
                fps = "\n".join(f"{k['type']}  {k['fingerprint']}" for k in keys)
                if not messagebox.askyesno("Confirm server identity",
                                           f"First connection to {keys[0]['pattern']}.\n\n{fps}\n\nCompare these fingerprints "
                                           "with your server administrator. Trust this server?"):
                    self._write_status(self.server_status, [("info", "Host Key", "not trusted; nothing sent")])
                    return
                remote.ssh.trust(keys)
            then()
        self._work("Host key", remote.ssh.host_key_state, done)

    def test_connection(self):
        r = self._remote()
        if r:
            self._host_key_then(r, lambda: self._remote_call("Test Connection", r.test_connection, self._show_info))

    def connect_server(self):
        r = self._remote()
        if r:
            def go():
                def fn():
                    ms = r.ssh.connect()
                    info = r.test_connection()
                    info["latency_ms"] = round(ms)
                    return info
                self._remote_call("Connect", fn, self._show_info)
            self._host_key_then(r, go)

    def disconnect_server(self):
        if self.remote:
            if self.remote.ssh.run_shares_connection and self.remote_job and self.remote.connected_run(self.remote_job):
                if not messagebox.askyesno("Disconnect", "The running experiment uses this connection. Disconnecting ends "
                                           "the run on the server. Disconnect anyway?"):
                    return
            self.remote.ssh.disconnect()
        self.remote_state = "Not connected"
        self._write_status(self.server_status, [("info", "Server", "Disconnected")])
        self.refresh_home_state()

    def refresh_resources(self):
        r = self._remote()
        if r:
            self._remote_call("Refresh Resources", r.test_connection, self._show_info)

    def _remote_call(self, label, fn, done):
        self._write_status(self.server_status, [("run", label, "working…")])
        self._work(label, fn, done)

    def _show_info(self, info):
        self.remote_info = info
        self.remote_state = "Connected"
        self._write_status(self.server_status, self._server_rows(info))
        self.refresh_home_state()

    def remote_check(self):
        r = self._remote()
        if r:
            def fn():
                info = r.test_connection()
                return info, (r.verify() if info["deployment"].get("current") else None)

            def done(res):
                info, ver = res
                self._show_info(info)
                if ver:
                    self._write_status(self.server_status, [("ok" if ver.get("ok") else "fail", "Verify",
                                                             f"{ver.get('release_files')} files, mismatched {len(ver.get('mismatched') or [])}"
                                                             f", real data {'ready' if ver.get('real_data_ready') else 'not ready'}")],
                                       clear=False)
            self._remote_call("Check Environment", fn, done)

    def remote_deploy(self, update=False):
        from ..remote.client import build_bundle
        r = self._remote()
        if not r:
            return
        manifest, archive = build_bundle()
        if not messagebox.askyesno("Deploy" if not update else "Update",
                                   f"Upload {len(manifest['files'])} public release files ({len(archive) / 1e6:.1f} MB) to "
                                   f"{r.cfg.remote_dir}/releases on {r.cfg.target}?\n\nNo keys, .env files, SSH keys, "
                                   "virtual environments, logs or run records are uploaded. Existing projects are never "
                                   "overwritten; the folder must be empty or already used by this program."):
            return
        self._remote_call("Update" if update else "Deploy", r.update if update else r.deploy,
                          lambda res: self._write_status(self.server_status, [("ok", "Deploy", f"release {res.get('release')} "
                                                                               f"({res.get('files')} files verified by SHA-256)")]))

    def remote_update(self):
        self.remote_deploy(update=True)

    def remote_install(self):
        r = self._remote()
        if r and messagebox.askyesno("Install Dependencies",
                                     "Create a separate virtual environment in <working dir>/venv on the server and install "
                                     "the pinned requirements with pip (the server downloads them from PyPI). No sudo; the "
                                     "server's Python is not changed. Continue?"):
            self._remote_call("Install Dependencies", r.install_dependencies,
                              lambda res: self._write_status(self.server_status, [("ok", "Dependencies", "installed in " + res["venv"])]))

    def remote_verify(self):
        r = self._remote()
        if r:
            self._remote_call("Verify", r.verify, lambda v: self._write_status(self.server_status, [
                ("ok" if v.get("ok") else "fail", "Verify", f"version {v.get('version')}, {v.get('release_files')} files, "
                 f"mismatched {len(v.get('mismatched') or [])}"),
                ("info", "Modules", ", ".join(k for k, x in (v.get("modules") or {}).items() if x))]))

    def _data_rows(self, res):
        rows = []
        for key, label in (("skillret", "SkillRet (remote)"), ("model", "Dense Model (remote)")):
            x = res.get(key) or {}
            rows.append(("ok" if x.get("ok") else "fail", label, x.get("detail", "?")))
        return rows

    def remote_data_check(self):
        r = self._remote()
        if r:
            def done(res):
                self.remote_data = res
                self._write_status(self.server_status, [("info", "Dataset Location", "Remote")] + self._data_rows(res))
                self.refresh_home_state()
            self._remote_call("Remote Data", r.data_status, done)

    def remote_data_upload(self):
        from .. import protocols
        from ..datasets import check_skillret, check_model
        r = self._remote()
        if not r:
            return
        sk, md = self.v_skillret.get(), self.v_model.get()
        if not messagebox.askyesno("Upload Local Copies", "Verify the local SkillRet files and dense model, then upload them to "
                                   "<working dir>/data on the server, where every file is hash-checked again?"):
            return

        def fn():
            proto = protocols.load("FRESH_1000")
            a, b = check_skillret(sk, proto), check_model(md)
            if not a["ok"] or not b["ok"]:
                raise ValueError("LOCAL_DATA_NOT_VERIFIED: " + (a["detail"] if not a["ok"] else b["detail"]))
            split = proto["data_split"]
            r.data_upload("skillret", Path(sk).expanduser(), [f"data/queries/{split}.jsonl", f"data/skills/{split}.jsonl"])
            names = [p.relative_to(Path(md).expanduser()).as_posix() for p in Path(md).expanduser().rglob("*") if p.is_file()]
            r.data_upload("minilm", Path(md).expanduser(), names)
            return r.data_status()
        self._remote_call("Upload", fn, lambda res: self._write_status(self.server_status, self._data_rows(res)))

    def remote_data_fetch(self, kind):
        from ..datasets import SKILLRET_REPO, SKILLRET_COMMIT, MODEL_UPSTREAM_GUESS
        r = self._remote()
        if not r:
            return
        src = f"{SKILLRET_REPO}@{SKILLRET_COMMIT[:8]}" if kind == "skillret" else MODEL_UPSTREAM_GUESS
        if not messagebox.askyesno("Confirm Download", f"The server downloads {kind} from the official source {src} "
                                   "(pinned revision, TLS verified, SHA-256 checked). Continue?"):
            return
        self._remote_call("Download on Server", lambda: r.data_fetch(kind, confirmed=True),
                          lambda res: self._write_status(self.server_status, self._data_rows(res)))

    #remote runs
    def _remote_credential(self):
        """Key for a remote live run: server variable (None) or this session's key with explicit consent."""
        mode = self.sv["credential_mode"].get()
        if mode == "server_env":
            return None
        if mode == "session_key":
            if not self.secrets.is_set:
                messagebox.showerror("Run blocked", "API Key Required (API Configuration).")
                return False
            if not messagebox.askyesno("Send API key to the server",
                                       "Send the API key held in this session to the remote run? It travels inside the encrypted "
                                       "SSH connection on standard input, is kept only in the run's memory, and is never written "
                                       "to the server. Your key is not uploaded otherwise."):
                return False
            return self.secrets.reveal_for_client()
        messagebox.showerror("Run blocked", "Choose a Remote API Credential on the Server Configuration page.")
        return False

    def _launch_remote(self, cfg, key):
        r = self._remote()
        if not r:
            return self._start_aborted()
        cfg.index_cache = bool(self.v_index_cache.get())
        self.exec_location = "Remote"
        self.remote_job = None
        token = self._begin_monitor(cfg, remote=True)
        self.m_run.configure(text=f"Submitting to {r.cfg.target} ({L.MODE_TEXT[r.cfg.mode]})…")

        def fn():
            return r.start(cfg, session_key=key)

        def done(job):
            self.remote_job = job
            self._show_job(job)
            self.schedule(500, lambda: self._remote_poll(token))

        def failed(text):
            if token != self.launch_token:
                return
            if self.remote_job:
                self._show_job(self.remote_job)     #may have reached the server: shown as not known, never resent
            else:
                self.m_run.configure(text="Not submitted: " + text.splitlines()[0])
        self._work("Remote Run", fn, done, failed)

    def _show_job(self, job, note: str = ""):
        state = job.get("state")
        text = f"Remote job {job['job_id']} ({L.MODE_TEXT.get(job.get('process_mode'), job.get('process_mode'))}): {self.run_state_text()}"
        ex = job.get("exit") or {}
        if state in ("FAILED", "STOPPED") and (ex.get("error") or ex.get("detail")):
            text += f"\n{ex.get('error_type') or ''} {ex.get('error') or ex.get('detail')}".rstrip()
        if state in L.UNRESOLVED:
            text += "\nThe outcome is not known yet; the run is never resubmitted. Press Refresh to ask the server again."
        if note:
            text += "\n" + note
        self.m_run.configure(text=text)
        self._refresh_once = True
        self.update_nav_status()

    def _remote_poll(self, token):
        if token != self.launch_token or not self.remote_job or getattr(self, "_syncing", False):
            return
        self._syncing = True
        job = self.remote_job
        mirror = Path(self.v_output.get()).expanduser() / f"remote-{job['job_id']}-events.jsonl"

        def fn():
            return self.remote.sync(job, sink=lambda e: self.q.put(("event", token, e)), mirror=mirror)

        def done(res):
            self._syncing = False
            state = job.get("state")
            self._show_job(job)
            if res.get("more"):
                self.schedule(300, lambda: self._remote_poll(token))
            elif state in L.TERMINAL:
                self._remote_settled(job)
            elif state in L.UNRESOLVED and not self.remote.connected_run(job):
                self._remote_settled(job)
            else:
                self.schedule(2000, lambda: self._remote_poll(token))
        self._work("Remote Sync", fn, done)

    def _remote_settled(self, job):
        """Polling stops; an unresolved job keeps blocking new starts until it is resolved."""
        self.running = False
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="normal" if job.get("state") in L.UNRESOLVED and job.get("stop_token") else "disabled")
        note = ""
        if job.get("state") == "COMPLETED":
            note = "Download Results fetches and verifies the run folder."
        elif job.get("state") in ("FAILED", "STOPPED"):
            note = "Diagnostic Report shows the server's exit record."
        self._show_job(job, note)
        self.refresh_home_state()

    def _stop_answer(self, res):
        if res.get("ok"):
            note = f"Stop requested ({res.get('delivered')}); waiting for the server to confirm."
        else:
            note = actionable(f"Stop not sent: {res.get('error')}")
        if self.remote_job:
            self._show_job(self.remote_job, note)

    def _remote_lost(self, label, msg):
        """Sync problems never resend a run; a persistent run keeps going while its own connection is open."""
        self._syncing = False
        job = self.remote_job
        if not job:
            return
        errors = job.setdefault("sync_errors", [])
        errors.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "error": str(msg)[:200]})
        del errors[:-50]
        if self.remote and self.remote.connected_run(job):
            self.remote.poll(job)
            self._show_job(job, f"Status sync failed ({msg}); the run continues on its own connection. Retrying.")
            self.schedule(5000, lambda: self._remote_poll(self.launch_token))
            return
        if self.remote:
            self.remote.poll(job)
        self._show_job(job, actionable(f"Connection problem: {msg}. The state shown is the last one confirmed."))
        if job.get("state") not in L.ACTIVE:
            self._remote_settled(job)

    def remote_refresh(self):
        if self.remote_job and self.remote:
            self._syncing = False
            self._remote_poll(self.launch_token)

    def remote_reconnect(self):
        if not (self.remote_job and self._remote(quiet=True)):
            messagebox.showinfo("Reconnect", "No remote run in this session.")
            return

        def fn():
            if self.remote.ssh.multiplex and not self.remote.ssh.connected():
                self.remote.ssh.connect()
            return True

        def done(_):
            #only checks the server's records; nothing is submitted again
            self.running = self.remote_job.get("state") in L.ACTIVE
            self.btn_stop.configure(state="normal")
            self._syncing = False
            self._remote_poll(self.launch_token)
        self._work("Reconnect", fn, done)

    def release_remote_run(self) -> bool:
        """Before quitting: a persistent run ends with its connection, so the user decides."""
        held = self.remote_job and self.remote and self.remote.connected_run(self.remote_job)
        if held and not messagebox.askyesno("Quit", "A remote run is held by this window's SSH connection (Persistent SSH). "
                                            "Closing the connection ends the run on the server. Quit anyway?"):
            return False
        if held:
            self.remote.disconnect(self.remote_job)
        return True

    def diagnostic_report(self) -> str:
        """Sanitized report of the current run for inspection or copying; no keys, tokens or home paths."""
        from .app import tilde_text
        job = self.remote_job if self.exec_location == "Remote" else None
        lines = [f"{TITLE} {VERSION} diagnostic report",
                 f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
                 f"Execution: {self.execution_target_text()}", f"Run state: {self.run_state_text()}"]
        sub = getattr(self, "submitted", None) or {}
        if sub:
            lines.append(f"Submitted: provider {sub.get('provider')}, candidates {sub.get('candidates')}, "
                         f"{sub.get('experiment_mode')} {sub.get('round_id')}, tasks {sub.get('tasks')}")
        if job:
            lines += [f"Job: {job.get('job_id')}  process mode: {job.get('process_mode')}  started: {job.get('started_utc')}",
                      "Milestones: " + (", ".join(job.get("milestones") or []) or "none received")]
            ex = job.get("exit") or {}
            for k in ("status", "error_type", "error", "detail", "returncode", "signal", "stop_reason", "last_milestone", "run_id"):
                if ex.get(k) is not None:
                    lines.append(f"Exit {k}: {ex[k]}")
            if ex.get("log_tail"):
                lines += ["Worker log tail:"] + ["  " + str(x) for x in ex["log_tail"]]
            if ex.get("traceback"):
                lines += ["Traceback (sanitized):"] + ["  " + x for x in str(ex["traceback"]).splitlines()[-25:]]
            if job.get("detail"):
                lines.append(f"Detail: {job['detail']}")
            for key, title in (("diagnostics", "Connection diagnostics"), ("sync_errors", "Sync errors"),
                               ("refused_transitions", "Refused state transitions")):
                if job.get(key):
                    lines += [title + ":"] + ["  " + json.dumps(x, default=str) if not isinstance(x, str) else "  " + x
                                              for x in job[key][-20:]]
            guard = job.get("download_guard")
            if guard:
                lines.append(f"Download check: {len(guard.get('failed') or [])} problem(s); folder {job.get('downloaded_to')}")
        m = self.monitor
        if m is not None:
            t = m.phase_totals()
            status = m.status
            if job and job.get("state") not in L.ACTIVE and not m.final:
                #the receipt arrives with the download; the run state above is the server's
                last = m.status[len("RUNNING"):].strip() if m.status.startswith("RUNNING") else ""
                status = f"events up to {last or 'the start'}; final receipt not downloaded yet"
            lines.append(f"Monitor: {status}; events stale/duplicate/foreign {t['stale_events']}/{t['duplicate_events']}/"
                         f"{t['foreign_events']}")
        return tilde_text(redact("\n".join(lines)))

    def show_diagnostic_report(self):
        text = self.diagnostic_report()
        win = tk.Toplevel(self.root)
        win.title("Diagnostic Report")
        box = tk.Text(win, width=100, height=30, wrap="word")
        box.insert("1.0", text)
        box.configure(state="disabled")
        box.pack(fill="both", expand=True, padx=10, pady=10)
        row = tk.Frame(win)
        row.pack(pady=(0, 10))

        def copy():
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        tk.Button(row, text="Copy to Clipboard", command=copy).pack(side="left", padx=6)
        tk.Button(row, text="Close", command=win.destroy).pack(side="left")
        return win

    def remote_download(self):
        if not (self.remote_job and self.remote):
            messagebox.showinfo("Download Results", "No remote run in this session.")
            return
        job = self.remote_job
        folder = Path(self.v_output.get()).expanduser()    #read here: worker threads never touch the window

        def fn():
            dest = self.remote.download(job, folder)
            found = dest / str(job.get("run_id")) / "PUBLIC_RUN_SUMMARY.json"
            summary = json.loads(found.read_text())
            summary["run_dir"] = str(found.parent)
            return summary

        def done(summary):
            self.run_summary = summary
            if self.monitor is not None:
                self.monitor.finish(summary["receipt"])
            self.fill_results_from_run(summary)
            self._refresh_once = True
            self.refresh_home_state()
            from .app import tilde
            guard = job.get("download_guard") or {}
            messagebox.showinfo("Download Results", f"Saved to {tilde(summary['run_dir'])}\n{guard.get('files_checked')} files "
                                f"match the server's SHA-256 manifest; reconciled: {guard.get('reconciled')}.")
        self._work("Download Results", fn, done)
