from __future__ import annotations

import json
import os
import platform
import queue
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

from .. import TITLE, VERSION, PAPER, AUTHOR, AFFILIATION, ORCID, FROZEN_ALGORITHM_RELEASE, PAPER_MODEL, RELEASE_ROOT
from .. import settings as app_settings
from ..paths import default_output_dir
from ..secrets_store import (SecretStore, keyring_available, keyring_save, keyring_load, keyring_delete, redact, DEFAULT_ENV_VAR,
                             credential_store_name, read_env_value)
from ..tls import free_check as free_connectivity_check
from ..remote import lifecycle as L
from .server_page import ServerPage, actionable

THEMES = {
    "light": {"bg": "#fcfcfb", "panel": "#f2f1ee", "fg": "#0b0b0b", "muted": "#52514e", "accent": "#2a78d6", "ok": "#008300",
              "warn": "#a66a00", "fail": "#c62828", "entry": "#ffffff", "sel": "#d6e6fa", "banner": "#fff3d6"},
    "dark": {"bg": "#1a1a19", "panel": "#242423", "fg": "#f0efec", "muted": "#c3c2b7", "accent": "#3987e5", "ok": "#0ca30c",
             "warn": "#c98500", "fail": "#e66767", "entry": "#2c2c2b", "sel": "#2d4a6e", "banner": "#4a3c14"},
}
PLAN_LABELS = {"round_id": "Round", "experiment_mode": "Mode", "provider_mode": "Provider", "task_count": "Tasks",
               "worst_case_usd": "Worst-Case Cost (USD)", "historical_mean_estimate_usd": "Estimated Cost (USD)",
               "dispatch_ceiling": "Request Limit", "model": "Model", "protocol_sha256": "Protocol SHA-256"}
TAG_TEXT = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]", "info": "[INFO]", "skip": "[SKIP]", "run": "[RUN ]"}
WRAP = 650          #fits the narrowest window (980 px minus the sidebar)
CANDIDATE_TEXT = {"SKILLRET_LOCAL": "SkillRet (BM25 + MiniLM, RRF)", "SYNTHETIC": "SYNTHETIC (generated test candidates)"}
PROVIDER_TEXT = {"FAKE": "Fake (simulated responses, no paid requests)", "LIVE": "Live (paid TypeSafe API)"}


def display_value(v) -> str:
    """Compact on-screen value."""
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return repr(v) if len(repr(v)) <= 12 else f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(display_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "; ".join(f"{k} {display_value(x)}" for k, x in v.items())
    return str(v)


def load_settings() -> dict:
    return app_settings.load()


def save_settings(values: dict) -> None:
    app_settings.save(values)


def tilde(path) -> str:
    """Show home-folder paths as ~/..."""
    if not path:
        return ""
    p = str(Path(str(path)).expanduser())
    home = str(Path.home())
    return "~" + p[len(home):] if p == home or p.startswith(home + os.sep) else p


def tilde_text(text: str) -> str:
    home = str(Path.home())
    return str(text).replace(home + os.sep, "~" + os.sep).replace(home, "~") if home and home != os.sep else str(text)


def open_folder(path: str) -> None:
    if platform.system() == "Darwin":
        subprocess.run(["open", path], check=False)
    elif platform.system() == "Windows":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.run(["xdg-open", path], check=False)


class App(ServerPage):
    PAGES = ("Home", "API Configuration", "Server Configuration", "Dataset", "Experiment", "Budget", "Live Monitor", "Results")

    def __init__(self, root: tk.Tk, *, theme: str | None = None):
        self.root = root
        self._timers: set = set()
        #aqua buttons ignore the background colour
        self.aqua = root.tk.call("tk", "windowingsystem") == "aqua"
        self.settings = load_settings()
        self.theme = theme or self.settings.get("theme") or "light"
        self.secrets = SecretStore()
        self.q: queue.Queue = queue.Queue()
        self.env_report: dict | None = None
        self.offline_result: dict | None = None
        self.run_summary: dict | None = None
        self.monitor = None
        self.cancel = threading.Event()
        self.running = False
        self.starting = False          #set on the first click, before the plan is computed
        self.plan_seq = 0              #id of the newest plan request; only it writes the plan pane
        self.start_token = None        #identity of the pending start; cleared once it launches or aborts
        self.launch_token = 0          #events of earlier launches are dropped
        self.dropped_events = 0
        self.connectivity = "Not tested"
        self.tls_result: dict | None = None
        self.remote_data: dict | None = None
        self.exec_location = "Local"
        self.run_mode = None
        root.title(f"{TITLE} {VERSION}")
        root.geometry("1180x760")
        root.minsize(980, 640)
        self.style = ttk.Style(root)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self._vars()
        self._layout()
        self.apply_theme(self.theme)
        self.show("Home")
        root.bind("<Destroy>", self._on_destroy, add="+")
        self.schedule(100, self._poll)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.schedule(300, self.restore_credential)

    def schedule(self, ms: int, fn):
        """Timer that is cancelled when the window is destroyed."""
        holder = {}

        def fire():
            self._timers.discard(holder.get("id"))
            fn()
        holder["id"] = self.root.after(ms, fire)
        self._timers.add(holder["id"])

    def _cancel_timers(self):
        for t in list(self._timers):
            try:
                self.root.after_cancel(t)
            except tk.TclError:
                pass
        self._timers.clear()

    def _on_destroy(self, event):
        #pending timers would otherwise fire into a later window
        if event.widget is self.root:
            self._cancel_timers()

    def dispose(self):
        """Stop timers and remove this window's widgets; the Tk root stays open."""
        self._cancel_timers()
        self.secrets.clear()
        for w in self.root.winfo_children():
            w.destroy()

    def _vars(self):
        s = self.settings
        e, b = s.get("experiment") or {}, s.get("budget") or {}
        self.v_output = tk.StringVar(value=tilde(s.get("output_dir") or default_output_dir()))
        self.v_skillret = tk.StringVar(value=tilde(s.get("skillret_dir") or ""))
        self.v_model = tk.StringVar(value=tilde(s.get("model_dir") or ""))
        self.v_mode = tk.StringVar(value=e.get("experiment_mode") or "PAPER_REPRODUCTION")
        self.v_round = tk.StringVar(value=e.get("round_id") or "FRESH_1000")
        #live is never restored: it must be chosen again in each session
        self.v_provider = tk.StringVar(value="FAKE")
        self.v_source = tk.StringVar(value=e.get("candidate_source") or "SYNTHETIC")
        self.v_custom_n = tk.StringVar(value=str(e.get("custom_task_count") or "100"))
        self.v_custom_label = tk.StringVar(value=e.get("custom_label") or "my-custom-run")
        self.v_max_req = tk.StringVar(value=str(b.get("max_requests") or ""))
        self.v_max_usd = tk.StringVar(value=str(b.get("max_usd") or ""))
        self.v_max_min = tk.StringVar(value=str(b.get("max_minutes") or ""))
        self.v_key = tk.StringVar(value="")
        self.v_show_key = tk.BooleanVar(value=False)
        self.v_env_name = tk.StringVar(value=s.get("env_var_name") or DEFAULT_ENV_VAR)
        self.v_theme = tk.StringVar(value=self.theme)
        self.v_index_cache = tk.BooleanVar(value=True)
        self._server_vars()

    def persist(self):
        """Save non-sensitive inputs so they are restored next time."""
        self.settings.update({
            "output_dir": self.v_output.get(), "skillret_dir": self.v_skillret.get(), "model_dir": self.v_model.get(),
            "env_var_name": self.v_env_name.get().strip() or DEFAULT_ENV_VAR, "execution_mode": self.v_exec.get(),
            "server": self._server_dict(),
            "budget": {"max_requests": self.v_max_req.get().strip(), "max_usd": self.v_max_usd.get().strip(),
                       "max_minutes": self.v_max_min.get().strip()},
            "experiment": {"experiment_mode": self.v_mode.get(), "round_id": self.v_round.get(),
                           "custom_task_count": self.v_custom_n.get().strip(), "custom_label": self.v_custom_label.get(),
                           "candidate_source": self.v_source.get()}})
        save_settings(self.settings)

    def _layout(self):
        self.nav = tk.Frame(self.root, width=210)
        self.nav.pack(side="left", fill="y")
        self.nav.pack_propagate(False)   #fixed sidebar width
        self.body = tk.Frame(self.root)
        self.body.pack(side="left", fill="both", expand=True)
        self.status_bar = tk.Label(self.root, anchor="w")
        tk.Label(self.nav, text=TITLE, font=("TkDefaultFont", 16, "bold")).pack(anchor="w", padx=14, pady=(16, 0))
        tk.Label(self.nav, text=VERSION, font=("TkDefaultFont", 10)).pack(anchor="w", padx=14, pady=(0, 14))
        self.nav_buttons = {}
        for name in self.PAGES:
            b = tk.Button(self.nav, text=name, anchor="w", relief="flat", bd=0, padx=14, pady=7, command=lambda n=name: self.show(n))
            b.pack(fill="x")
            self.nav_buttons[name] = b
        tk.Frame(self.nav, height=12).pack()
        tk.Label(self.nav, text="Theme").pack(anchor="w", padx=14)
        row = tk.Frame(self.nav)
        row.pack(anchor="w", padx=10)
        for t in ("light", "dark"):
            tk.Radiobutton(row, text=t.title(), value=t, variable=self.v_theme, command=lambda: self.apply_theme(self.v_theme.get())).pack(side="left")
        self.nav_status = tk.Label(self.nav, text="", justify="left", wraplength=190, font=("TkDefaultFont", 9))
        self.nav_status.pack(side="bottom", anchor="w", padx=14, pady=12)
        self.pages, self.page_inner, self.page_canvas = {}, {}, {}
        for name in self.PAGES:
            frame, inner, canvas = self._scroll_page(self.body)
            self.pages[name], self.page_inner[name], self.page_canvas[name] = frame, inner, canvas
            getattr(self, "_page_" + name.lower().replace(" ", "_"))(inner)
        self.root.bind_all("<MouseWheel>", self._on_wheel, add="+")
        self.root.bind_all("<Button-4>", self._on_wheel, add="+")
        self.root.bind_all("<Button-5>", self._on_wheel, add="+")

    def _scroll_page(self, parent):
        """Page that scrolls vertically when the window is smaller than its content."""
        frame = tk.Frame(parent)
        canvas = tk.Canvas(frame, highlightthickness=0, bd=0)
        bar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas)
        item = canvas.create_window(0, 0, window=inner, anchor="nw")

        def fit(_=None):
            canvas.itemconfigure(item, width=canvas.winfo_width(), height=max(inner.winfo_reqheight(), canvas.winfo_height()))
            canvas.configure(scrollregion=(0, 0, inner.winfo_reqwidth(), max(inner.winfo_reqheight(), canvas.winfo_height())))
        canvas.bind("<Configure>", fit)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        frame.fit = fit
        return frame, inner, canvas

    def _on_wheel(self, event):
        canvas = self.page_canvas.get(getattr(self, "current", None))
        if canvas is None:
            return
        w = event.widget
        if isinstance(w, str) or w.winfo_class() in ("Text", "Treeview", "TCombobox", "Listbox"):
            return
        inner = self.page_inner[self.current]
        if inner.winfo_reqheight() <= canvas.winfo_height():
            return
        step = -1 if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0 else 1
        canvas.yview_scroll(step, "units")

    def _title(self, parent, text, sub=None):
        tk.Label(parent, text=text, font=("TkDefaultFont", 18, "bold"), anchor="w").pack(fill="x", padx=22, pady=(18, 2))
        if sub:
            tk.Label(parent, text=sub, anchor="w", justify="left", wraplength=WRAP, fg=THEMES[self.theme]["muted"]).pack(fill="x", padx=22, pady=(0, 10))

    def _section(self, parent, text):
        f = tk.LabelFrame(parent, text=" " + text + " ", padx=12, pady=8)
        f.pack(fill="x", padx=22, pady=6)
        return f

    def _status_list(self, parent, height=12):
        #real family of the fixed-width font
        mono = tkfont.nametofont("TkFixedFont").actual()["family"]
        t = tk.Text(parent, height=height, wrap="none", relief="flat", font=(mono, 11))
        t.pack(fill="both", expand=True, padx=22, pady=6)
        for k, color in (("ok", "ok"), ("warn", "warn"), ("fail", "fail"), ("info", "accent"), ("skip", "muted"), ("run", "accent")):
            t.tag_configure(k, foreground=THEMES[self.theme][color], font=(mono, 11, "bold"))
        t.configure(state="disabled")
        return t

    def _write_status(self, widget: tk.Text, rows, clear=True):
        widget.configure(state="normal")
        if clear:
            widget.delete("1.0", "end")
        for status, label, value in rows:
            widget.insert("end", TAG_TEXT.get(status, "[ ?? ]"), status)
            widget.insert("end", f" {label:<34} {value}\n")
        widget.configure(state="disabled")

    def _page_home(self, f):
        self._title(f, TITLE, PAPER)
        info = self._section(f, "About")
        for k, v in (("Author", AUTHOR), ("Affiliation", AFFILIATION), ("ORCID", ORCID), ("Version", VERSION),
                     ("Frozen algorithms", FROZEN_ALGORITHM_RELEASE), ("Paper model", PAPER_MODEL + " (TypeSafe Jev)")):
            r = tk.Frame(info)
            r.pack(fill="x")
            tk.Label(r, text=k, width=18, anchor="w").pack(side="left")
            tk.Label(r, text=v, anchor="w", wraplength=540, justify="left").pack(side="left")
        modes = self._section(f, "Modes")
        for t in ("Offline Reproduction — frozen records, no API",
                  "Fake Provider — synthetic responses, no cost",
                  "Live Experiment — paid TypeSafe API requests (API Key Required)"):
            tk.Label(modes, text="•  " + t, anchor="w", justify="left", wraplength=WRAP).pack(fill="x")
        acts = tk.Frame(f)
        acts.pack(fill="x", padx=22, pady=8)
        tk.Button(acts, text="Check Environment", command=self.check_environment).pack(side="left", padx=(0, 8))
        tk.Button(acts, text="Offline Reproduction", command=self.run_offline).pack(side="left", padx=8)
        tk.Button(acts, text="Fake Provider", command=self.fake_demo).pack(side="left", padx=8)
        tk.Button(acts, text="Open Release Folder", command=lambda: open_folder(str(RELEASE_ROOT))).pack(side="left", padx=8)
        self.home_state = self._status_list(f, 10)
        self.home_env = self._status_list(f, 8)
        self._write_status(self.home_env, [("info", "Environment", "Not checked")])

    def _page_api_configuration(self, f):
        self._title(f, "API Configuration", "Keys stay in memory unless saved to the " + credential_store_name() + ".")
        p = self._section(f, "Provider")
        for k, v in (("Provider", "TypeSafe (official SDK, typesafe-sdk 0.7.5)"), ("Endpoint", "https://api.typesafe.ai/v1/systemone"),
                     ("Model", PAPER_MODEL), ("Retries", "0"), ("Timeout", "20 s per request")):
            r = tk.Frame(p)
            r.pack(fill="x")
            tk.Label(r, text=k, width=12, anchor="w").pack(side="left")
            tk.Label(r, text=v, anchor="w").pack(side="left")
        k = self._section(f, "API Key")
        r = tk.Frame(k)
        r.pack(fill="x")
        tk.Label(r, text="Key", width=12, anchor="w").pack(side="left")
        self.key_entry = tk.Entry(r, textvariable=self.v_key, show="•", width=40)
        self.key_entry.pack(side="left")
        tk.Checkbutton(r, text="Show Key", variable=self.v_show_key,
                       command=lambda: self.key_entry.configure(show="" if self.v_show_key.get() else "•")).pack(side="left", padx=8)
        r2 = tk.Frame(k)
        r2.pack(fill="x", pady=6)
        tk.Button(r2, text="Use Key", command=self.use_key).pack(side="left")
        tk.Button(r2, text="Clear Key", command=self.clear_key).pack(side="left", padx=6)
        r2 = tk.Frame(k)
        r2.pack(fill="x", pady=(0, 6))
        tk.Label(r2, text="Variable:").pack(side="left")
        tk.Entry(r2, textvariable=self.v_env_name, width=18).pack(side="left")
        tk.Button(r2, text="Load from Environment", command=self.load_env_key).pack(side="left", padx=4)
        tk.Button(r2, text="Import API Key from .env…", command=self.import_env_file).pack(side="left", padx=4)
        r3 = tk.Frame(k)
        r3.pack(fill="x")
        state = "normal" if keyring_available() else "disabled"
        tk.Button(r3, text="Save to Credential Store", state=state, command=self.keyring_save).pack(side="left")
        tk.Button(r3, text="Load from Credential Store", state=state, command=self.keyring_load).pack(side="left", padx=6)
        tk.Button(r3, text="Delete from Credential Store", state=state, command=self.keyring_delete).pack(side="left")
        if state == "disabled":
            tk.Label(k, text="Credential store unavailable (keyring not installed); keys stay in memory only.",
                     anchor="w").pack(fill="x", pady=(4, 0))
        self.key_status = tk.Label(k, text="API Key: Not configured", anchor="w")
        self.key_status.pack(fill="x", pady=(6, 0))
        c = self._section(f, "Connection")
        tk.Label(c, anchor="w", justify="left", wraplength=WRAP, text=(
            "After a key is configured, a free TLS check runs automatically: a handshake with api.typesafe.ai:443, "
            "no request, nothing billed. The key itself is verified only by a confirmed Live Experiment.")).pack(fill="x")
        tk.Button(c, text="Free Connection Check", command=self.connectivity_check).pack(anchor="w", pady=6)
        self.conn_status = tk.Label(c, text="TLS Connection: Not tested", anchor="w", justify="left")
        self.conn_status.pack(fill="x")

    def _page_dataset(self, f):
        self._title(f, "Dataset", "Files are verified by SHA-256 against the frozen protocol. Downloads ask first.")
        d = self._section(f, "SkillRet (Apache-2.0, anonymous-ed-benchmark/SKILLRET @ 2952a620)")
        r = tk.Frame(d)
        r.pack(fill="x")
        tk.Button(r, text="Download", command=lambda: self.download("skillret")).pack(side="right", padx=(4, 0))
        tk.Button(r, text="Verify", command=self.verify_skillret).pack(side="right", padx=4)
        tk.Button(r, text="Choose…", command=lambda: self._choose(self.v_skillret)).pack(side="right", padx=4)
        tk.Entry(r, textvariable=self.v_skillret, width=30).pack(side="left", fill="x", expand=True)
        m = self._section(f, "Dense Model (MiniLM, Apache-2.0)")
        r = tk.Frame(m)
        r.pack(fill="x")
        tk.Button(r, text="Download", command=lambda: self.download("model")).pack(side="right", padx=(4, 0))
        tk.Button(r, text="Import", command=self.import_model).pack(side="right", padx=4)
        tk.Button(r, text="Verify", command=self.verify_model).pack(side="right", padx=4)
        tk.Button(r, text="Choose…", command=lambda: self._choose(self.v_model)).pack(side="right", padx=4)
        tk.Entry(r, textvariable=self.v_model, width=30).pack(side="left", fill="x", expand=True)
        ix = self._section(f, "Retrieval Index Cache")
        r = tk.Frame(ix)
        r.pack(fill="x")
        tk.Checkbutton(r, text="Reuse a verified corpus index (bound to dataset, model, code and settings hashes)",
                       variable=self.v_index_cache).pack(side="left")
        tk.Button(r, text="Clear Index Cache", command=self.clear_index_cache).pack(side="right")
        self.index_status = tk.Label(ix, text="", anchor="w")
        self.index_status.pack(fill="x")
        o = self._section(f, "Frozen Records (included)")
        tk.Label(o, anchor="w", justify="left", wraplength=WRAP, text=(
            "data/frozen_records: derived per-task records of CALIBRATION_600, FINAL_1000 and FRESH_1000.")).pack(fill="x")
        self.data_status = self._status_list(f, 8)
        self.data_rows: dict = {}
        self.refresh_index_status()

    def _page_experiment(self, f):
        self._title(f, "Experiment", "Custom runs are always labelled CUSTOM.")
        m = self._section(f, "Mode")
        tk.Radiobutton(m, text="Paper Reproduction", value="PAPER_REPRODUCTION", variable=self.v_mode).pack(anchor="w")
        tk.Radiobutton(m, text="Custom (first N FRESH_1000 tasks, N = 1–1000)", value="CUSTOM", variable=self.v_mode).pack(anchor="w")
        r = tk.Frame(m)
        r.pack(fill="x", pady=4)
        tk.Label(r, text="Round").pack(side="left")
        ttk.Combobox(r, textvariable=self.v_round, values=("FRESH_1000", "FINAL_1000", "CALIBRATION_600"), width=18, state="readonly").pack(side="left", padx=6)
        tk.Label(r, text="   Custom N").pack(side="left")
        tk.Entry(r, textvariable=self.v_custom_n, width=6).pack(side="left", padx=4)
        tk.Label(r, text="  Label").pack(side="left")
        tk.Entry(r, textvariable=self.v_custom_label, width=18).pack(side="left", padx=4)
        pv = self._section(f, "Provider")
        tk.Radiobutton(pv, text="Fake Provider (synthetic, no cost)", value="FAKE", variable=self.v_provider).pack(anchor="w")
        tk.Radiobutton(pv, text="Live Experiment (TypeSafe API, paid)", value="LIVE", variable=self.v_provider).pack(anchor="w")
        cs = self._section(f, "Candidates")
        tk.Radiobutton(cs, text="Synthetic (Fake Provider only)", value="SYNTHETIC", variable=self.v_source).pack(anchor="w")
        tk.Radiobutton(cs, text="SkillRet (BM25 + dense RRF, top 20, local)", value="SKILLRET_LOCAL", variable=self.v_source).pack(anchor="w")
        ex = self._section(f, "Execution")
        tk.Radiobutton(ex, text="Local", value="LOCAL", variable=self.v_exec).pack(side="left")
        tk.Radiobutton(ex, text="Remote (Server Configuration)", value="REMOTE", variable=self.v_exec).pack(side="left", padx=12)
        o = self._section(f, "Output")
        r = tk.Frame(o)
        r.pack(fill="x")
        tk.Button(r, text="Choose…", command=lambda: self._choose(self.v_output)).pack(side="right", padx=(4, 0))
        tk.Entry(r, textvariable=self.v_output, width=30).pack(side="left", fill="x", expand=True)
        tk.Button(f, text="Review Plan", command=self.review_plan).pack(anchor="w", padx=22, pady=6)
        self.plan_text = self._status_list(f, 9)

    def _page_budget(self, f):
        from ..budget import BUDGET_TERMS_TEXT, PRICE_NOTE, RESERVE_PER_REQUEST
        self._title(f, "Budget", BUDGET_TERMS_TEXT)
        b = self._section(f, "Limits (required for Live Experiment)")
        for label, var, hint in (("Max Requests", self.v_max_req, "integer"), ("Max USD", self.v_max_usd, f"{RESERVE_PER_REQUEST} USD reserved per request"),
                                 ("Max Minutes", self.v_max_min, "optional")):
            r = tk.Frame(b)
            r.pack(fill="x", pady=2)
            tk.Label(r, text=label, width=18, anchor="w").pack(side="left")
            tk.Entry(r, textvariable=var, width=14).pack(side="left")
            tk.Label(r, text="  " + hint).pack(side="left")
        s = self._section(f, "Fixed Safety Settings")
        for t in ("Stop on unknown-state request: ON", "Retry of possibly billed requests: OFF",
                  "Worst-case reservation before dispatch: ON", "Paid execution by default: OFF"):
            tk.Label(s, text="✔  " + t, anchor="w").pack(fill="x")
        tk.Label(f, text=PRICE_NOTE, anchor="w", justify="left", wraplength=WRAP).pack(fill="x", padx=22, pady=6)
        tk.Button(f, text="Show Ledger and Costs", command=self.show_ledger).pack(anchor="w", padx=22)
        self.budget_text = self._status_list(f, 9)

    def _page_live_monitor(self, f):
        self._title(f, "Live Monitor", "Phase A: online Agreement Gate. Phase B: counterfactual completion of skipped tasks.")
        self.banner = tk.Label(f, text="", font=("TkDefaultFont", 11, "bold"), anchor="w", justify="left", wraplength=WRAP)
        self.banner.pack(fill="x", padx=22)
        self.m_status = tk.Label(f, text="Status: Ready", font=("TkDefaultFont", 12, "bold"), anchor="w", justify="left",
                                 wraplength=WRAP)
        self.m_status.pack(fill="x", padx=22, pady=4)
        self.m_run = tk.Label(f, text="", anchor="w", justify="left", wraplength=WRAP)
        self.m_run.pack(fill="x", padx=22)
        grid = tk.Frame(f)
        grid.pack(fill="x", padx=22, pady=6)
        self.bars = {}
        for i, (key, label) in enumerate((("rag", "Retrieval (RAG)"), ("a", "Phase A — Agreement Gate"),
                                          ("b", "Phase B — Completion"), ("paired", "Paired H0/H1"))):
            tk.Label(grid, text=label, width=24, anchor="w").grid(row=i, column=0, sticky="w", pady=3)
            bar = ttk.Progressbar(grid, length=200, maximum=100)
            bar.grid(row=i, column=1, sticky="w")
            val = tk.Label(grid, text="—", anchor="w", justify="left", wraplength=260)
            val.grid(row=i, column=2, sticky="w", padx=8)
            self.bars[key] = (bar, val)
        self.m_stats = self._status_list(f, 9)
        acts = tk.Frame(f)
        acts.pack(fill="x", padx=22, pady=(6, 0))
        self.btn_start = tk.Button(acts, text="Start Run", command=self.start_run)
        self.btn_start.pack(side="left")
        self.btn_stop = tk.Button(acts, text="Stop", command=self.stop_run, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        tk.Button(acts, text="Refresh", command=self.remote_refresh).pack(side="left", padx=6)
        tk.Button(acts, text="Reconnect", command=self.remote_reconnect).pack(side="left", padx=6)
        tk.Button(acts, text="Download Results", command=self.remote_download).pack(side="left", padx=6)
        tools = tk.Frame(f)
        tools.pack(fill="x", padx=22, pady=(4, 6))
        tk.Button(tools, text="Open Folder", command=self.open_last_run).pack(side="left")
        tk.Button(tools, text="Replay FRESH_1000", command=self.replay_fixture).pack(side="left", padx=6)
        tk.Button(tools, text="Diagnostic Report", command=self.show_diagnostic_report).pack(side="left", padx=6)

    def _page_results(self, f):
        self._title(f, "Results", "Evidence: HISTORICAL (frozen records), SYNTHETIC (Fake Provider) or LIVE (your run).")
        acts = tk.Frame(f)
        acts.pack(fill="x", padx=22)
        tk.Button(acts, text="Offline Reproduction", command=self.run_offline).pack(side="left")
        tk.Button(acts, text="Export Figures", command=self.export_figures).pack(side="left", padx=6)
        tk.Button(acts, text="Export Results", command=self.export_tables).pack(side="left")
        tk.Button(acts, text="Open Run Folder", command=self.open_last_run).pack(side="left", padx=6)
        self.results_note = tk.Label(f, text="No results yet.", anchor="w", justify="left", wraplength=WRAP)
        self.results_note.pack(side="bottom", fill="x", padx=22, pady=(0, 10))
        holder = tk.Frame(f)
        holder.pack(fill="both", expand=True, padx=22, pady=8)
        cols = ("metric", "value", "evidence")
        self.tree = ttk.Treeview(holder, columns=cols, show="headings", height=16)
        for c, w in zip(cols, (290, 240, 130)):
            self.tree.heading(c, text=c.title())
            self.tree.column(c, width=w, minwidth=80, anchor="w", stretch=True)
        scroll = ttk.Scrollbar(holder, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)

    def apply_theme(self, name: str):
        self.theme = name
        c = THEMES[name]
        self.settings["theme"] = name
        save_settings(self.settings)

        def paint(w):
            cls = w.winfo_class()
            try:
                if cls == "Canvas":
                    w.configure(bg=c["bg"])
                elif cls in ("Frame", "Labelframe", "Toplevel", "Tk"):
                    w.configure(bg=c["panel"] if w in (self.nav,) or self._in_nav(w) else c["bg"])
                    if cls == "Labelframe":
                        w.configure(fg=c["fg"])
                elif cls == "Label":
                    w.configure(bg=c["panel"] if self._in_nav(w) else c["bg"], fg=w.cget("fg") if getattr(w, "_keep_fg", False) else c["fg"])
                elif cls in ("Button",):
                    w.configure(bg=c["panel"], fg=self.button_fg(), activebackground=c["sel"], activeforeground=self.button_fg(),
                                highlightbackground=c["bg"])
                elif cls in ("Radiobutton", "Checkbutton"):
                    w.configure(bg=c["panel"] if self._in_nav(w) else c["bg"], fg=c["fg"], selectcolor=c["entry"], activebackground=c["sel"],
                                activeforeground=c["fg"])
                elif cls == "Entry":
                    w.configure(bg=c["entry"], fg=c["fg"], insertbackground=c["fg"], disabledbackground=c["panel"])
                elif cls == "Text":
                    w.configure(bg=c["entry"], fg=c["fg"], insertbackground=c["fg"])
                    for k, color in (("ok", "ok"), ("warn", "warn"), ("fail", "fail"), ("info", "accent"), ("skip", "muted"), ("run", "accent")):
                        w.tag_configure(k, foreground=c[color])
            except tk.TclError:
                pass
            for child in w.winfo_children():
                paint(child)

        paint(self.root)
        self.style.configure("Treeview", background=c["entry"], fieldbackground=c["entry"], foreground=c["fg"])
        self.style.configure("Treeview.Heading", background=c["panel"], foreground=c["fg"])
        self.style.configure("TProgressbar", background=c["accent"], troughcolor=c["panel"])
        self.style.configure("TCombobox", fieldbackground=c["entry"], foreground=c["fg"])
        self.highlight_nav()

    def button_fg(self) -> str:
        return THEMES["light"]["fg"] if self.aqua else THEMES[self.theme]["fg"]

    def _in_nav(self, w) -> bool:
        while w is not None:
            if w is self.nav:
                return True
            w = w.master
        return False

    def highlight_nav(self):
        c = THEMES[self.theme]
        for name, b in self.nav_buttons.items():
            active = getattr(self, "current", None) == name
            b.configure(bg=c["sel"] if active else c["panel"], fg=self.button_fg(), font=("TkDefaultFont", 11, "bold" if active else "normal"))

    def show(self, name: str):
        for frame in self.pages.values():
            frame.pack_forget()
        self.pages[name].pack(fill="both", expand=True)
        self.root.update_idletasks()
        self.pages[name].fit()
        prev = getattr(self, "current", None)
        self.current = name
        self._redraw_entries(self.pages[name])
        self.highlight_nav()
        self.update_nav_status()
        if prev is not None:
            self.persist()
        if name == "Home":
            self.refresh_home_state()

    def _redraw_entries(self, page):
        self.root.update_idletasks()
        stack = [page]
        while stack:
            w = stack.pop()
            if w.winfo_class() == "Entry":
                w.configure(relief=w.cget("relief"))
            stack.extend(w.winfo_children())

    def execution_target_text(self, *, selected: bool = False) -> str:
        """Execution target of the submitted run (or of the current selection); every page shows this text."""
        sub = None if selected else getattr(self, "submitted", None)
        if sub:
            return sub["execution"]
        if self.v_exec.get() != "REMOTE":
            return "Local (this computer)"
        host = self.sv["config_host"].get().strip() if self.sv["auth_method"].get() == "config" else self.sv["hostname"].get().strip()
        mode = L.MODE_TEXT.get(self.sv["process_mode"].get(), L.MODE_TEXT["persistent_ssh"])
        return f"Remote — {host or '(no server set)'} ({mode})"

    def run_state_text(self) -> str:
        """Canonical state of the current or last run."""
        job = self.remote_job if getattr(self, "exec_location", "Local") == "Remote" else None
        if job:
            st = L.JobState(job.get("state") or "UNKNOWN", "")
            for m in job.get("milestones") or []:
                st.milestone = m if st.milestone is None or L.MILESTONES.index(m) > L.MILESTONES.index(st.milestone) else st.milestone
            text = st.text()
            exit_status = (job.get("exit") or {}).get("status")
            return text + (f": {exit_status}" if st.terminal and exit_status else "")
        if self.starting:
            return "Submitting"
        if self.running:
            #a remote run without a job record has not been accepted by the server yet
            return "Submitting" if getattr(self, "exec_location", "Local") == "Remote" else "Running"
        if self.run_summary:
            status = self.run_summary.get("status")
            return ("Completed: " if status in ("TESTED_WITH_FAKE_PROVIDER", "LIVE_COMPLETED") else "Finished: ") + str(status)
        return "Ready"

    def update_nav_status(self):
        lines = [f"API Key: {'Configured' if self.secrets.is_set else 'Not configured'}", f"TLS: {self.connectivity}",
                 f"Execution: {self.execution_target_text()}", f"Run: {self.run_state_text()}"]
        self.nav_status.configure(text="\n".join(lines))

    def refresh_home_state(self):
        """One line per component: Environment, Dataset, Model, Index, API, TLS, Server, Experiment."""
        from ..retrieval import CorpusCache
        env = self.env_report
        local_ok = env and env["independence"]["local_execution"] == "Available"
        ds, md = self.data_rows.get("skillret"), self.data_rows.get("model")
        entries = CorpusCache().entries()
        remote = self.v_exec.get() == "REMOTE"
        rows = [("ok" if local_ok else "info", "Environment", "checked: local execution available" if local_ok else "not checked"),
                (ds[0][0] if ds else "info", "Dataset", (ds[0][2] if ds else "not verified") + (" (remote run uses server copy)" if remote else "")),
                (md[0][0] if md else "info", "Model", md[0][2] if md else "not verified"),
                ("ok" if entries else "info", "Index", f"Cached ({len(entries)} verified corpus index)" if entries else "not built yet"),
                ("ok" if self.secrets.is_set else "info", "API", f"Configured — {self.secrets.source_label}" if self.secrets.is_set else "not configured"),
                ("ok" if self.connectivity == "Connected" else "fail" if self.connectivity == "Failed" else "info", "TLS", self.connectivity),
                ("ok" if self.remote_state == "Connected" else "info", "Server", (self.remote_state if remote else "Local execution")),
                ("info", "Execution", self.execution_target_text()),
                ("run" if self.running else "info", "Experiment", self.run_state_text())]
        rows.append(("info", "Actual API Expenditure", "0 USD unless a confirmed Live Experiment runs"))
        self._write_status(self.home_state, rows)

    def _choose(self, var: tk.StringVar):
        path = filedialog.askdirectory(initialdir=str(Path(var.get()).expanduser()) if var.get() else str(Path.home()))
        if path:
            var.set(tilde(path))
            self.persist()

    def refresh_index_status(self):
        from ..retrieval import CorpusCache
        entries = CorpusCache().entries()
        text = "Index: " + ("; ".join(f"Cached — {e['split']} split, {e['skills']} skills, {e['bytes'] / 2**20:.1f} MiB, "
                                      f"built {e['created_utc']}" for e in entries) if entries else "not built yet (first run builds it)")
        self.index_status.configure(text=text)

    def clear_index_cache(self):
        from ..retrieval import CorpusCache
        if self.running or self.starting:
            messagebox.showinfo("Index cache", "Wait until the run has finished.")
            return
        if messagebox.askyesno("Clear Index Cache", "Delete the cached corpus index? The next SkillRet run rebuilds it."):
            n = CorpusCache().clear()
            self.refresh_index_status()
            self.refresh_home_state()
            messagebox.showinfo("Index cache", f"{n} cache files removed.")

    def _work(self, label: str, fn, done, failed=None):
        def target():
            try:
                self.q.put(("done", done, fn()))
            except Exception as exc:
                self.q.put(("error", label, tilde_text(redact(f"{type(exc).__name__}: {exc}")), failed))
        threading.Thread(target=target, daemon=True).start()

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                try:
                    self._handle(item)
                except Exception as exc:  # noqa: BLE001
                    #a failing callback must not stop the queue or leave a start pending
                    messagebox.showerror("Error", tilde_text(redact(f"{type(exc).__name__}: {exc}")))
                    if self.starting and not self.running:
                        self._start_aborted()
        except queue.Empty:
            pass
        try:
            if self.monitor is not None and (self.running or getattr(self, "_refresh_once", False)):
                self.refresh_monitor()
                self._refresh_once = False
        finally:
            self.schedule(150, self._poll)

    def _handle(self, item):
        if item[0] == "done":
            item[1](item[2])
        elif item[0] == "error":
            if item[1] in ("Remote Sync", "Reconnect"):
                self._remote_lost(item[1], item[2])
                return
            messagebox.showerror(item[1], actionable(item[2]))
            if item[1] == "Remote Run" and self.remote and getattr(self.remote, "last_job", None):
                self.remote_job = self.remote.last_job     #may have reached the server: never resent
            if item[1] in ("Run", "Remote Run"):
                self._run_finished(None)
            if item[3]:
                item[3](item[2])
        elif item[0] == "event":
            self._deliver(item[1], item[2])

    def check_environment(self):
        from ..environment import detect, summary_lines, server_dependency_scan
        self._write_status(self.home_env, [("run", "Environment", "checking…")])

        out_dir, configured, conn = str(Path(self.v_output.get()).expanduser()), self.secrets.is_set, self.connectivity

        def fn():  #worker thread: no tk access
            rep = detect(out_dir, api_configured=configured, api_connectivity=conn)
            scan = server_dependency_scan(RELEASE_ROOT)
            return rep, scan

        def done(res):
            rep, scan = res
            self.env_report = rep
            rows = summary_lines(rep)
            rows.append(("ok" if not scan["findings"] else "warn", "Server Dependency Scan",
                         f"{scan['files_scanned']} files, {len(scan['findings'])} findings"))
            self._write_status(self.home_env, rows)
        self._work("Environment", fn, done)

    #credentials
    def _key_configured(self):
        self.v_key.set("")
        self.key_status.configure(text=f"API Key: Configured   Credential Source: {self.secrets.source_label}")
        self.update_nav_status()
        self.refresh_home_state()
        self.auto_tls_check()

    def use_key(self):
        try:
            self.secrets.set(self.v_key.get())
        except ValueError as exc:
            messagebox.showerror("API key", str(exc))
            return
        self._key_configured()

    def clear_key(self):
        self.secrets.clear()
        self.v_key.set("")
        self.key_status.configure(text="API Key: Not configured")
        self.update_nav_status()
        self.refresh_home_state()

    def load_env_key(self):
        try:
            loaded = self.secrets.load_environment(self.v_env_name.get().strip() or DEFAULT_ENV_VAR)
        except ValueError as exc:
            messagebox.showerror("API key", str(exc))
            return
        if loaded:
            self._key_configured()
        else:
            messagebox.showinfo("API key", "That environment variable is not set.")

    def import_env_file(self):
        """Read one named variable from a .env file the user picks; nothing else is read or copied."""
        name = self.v_env_name.get().strip() or DEFAULT_ENV_VAR
        path = filedialog.askopenfilename(title=f"Choose a .env file containing {name}", initialdir=str(Path.home()))
        if not path:
            return
        try:
            value = read_env_value(path, name)
        except ValueError as exc:
            messagebox.showerror("Import API Key", str(exc))
            return
        choice = self.ask_storage()
        if choice is None:
            return
        self.secrets.set(value, "dotenv")
        value = None
        if choice == "store":
            self._save_to_store(confirm=False)
        self._key_configured()

    def ask_storage(self):
        """Use for this session (default) or save to the credential store."""
        win = tk.Toplevel(self.root)
        win.title("Import API Key")
        win.transient(self.root)
        win.grab_set()
        tk.Label(win, text="Key found. Where should it be kept?", justify="left").pack(padx=16, pady=12)
        out = {"v": None}
        row = tk.Frame(win)
        row.pack(pady=(0, 12), padx=16)
        b = tk.Button(row, text="Use for This Session", command=lambda: (out.update(v="session"), win.destroy()))
        b.pack(side="left", padx=4)
        tk.Button(row, text="Save to " + credential_store_name(), state="normal" if keyring_available() else "disabled",
                  command=lambda: (out.update(v="store"), win.destroy())).pack(side="left", padx=4)
        tk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=4)
        b.focus_set()
        win.bind("<Return>", lambda _e: (out.update(v="session"), win.destroy()))
        self.root.wait_window(win)
        return out["v"]

    def _save_to_store(self, confirm=True):
        if confirm and not messagebox.askyesno("Credential store", f"Save the key in the {credential_store_name()}? "
                                               "It is restored automatically next time."):
            return False
        try:
            keyring_save(self.secrets)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Credential store", type(exc).__name__)
            return False
        self.secrets.source = "keyring"
        self.settings["credential_store_saved"] = True
        save_settings(self.settings)
        return True

    def keyring_save(self):
        if not self.secrets.is_set:
            messagebox.showinfo("Credential store", "Enter and use a key first.")
            return
        if self._save_to_store():
            self._key_configured()

    def keyring_load(self):
        try:
            loaded = keyring_load(self.secrets)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Credential store", type(exc).__name__ + ": " + redact(str(exc))[:120])
            return
        if loaded:
            self._key_configured()
        else:
            messagebox.showinfo("Credential store", "No saved key.")

    def keyring_delete(self):
        keyring_delete()
        self.settings["credential_store_saved"] = False
        save_settings(self.settings)
        if self.secrets.source == "keyring":
            self.secrets.source = "typed"
        self.update_nav_status()

    def restore_credential(self):
        """Restore a key only if the user saved one before; nothing is scanned."""
        if not self.settings.get("credential_store_saved") or self.secrets.is_set or not keyring_available():
            return
        probe = SecretStore()

        def fn():
            return keyring_load(probe)

        def done(found):
            if found and not self.secrets.is_set:
                self.secrets.set(probe.reveal_for_client(), "keyring")
                probe.clear()
                self._key_configured()
        self._work("Credential store", fn, done)

    def auto_tls_check(self):
        """Free TLS check in the background after a key is configured; no request and no dialog."""
        self.conn_status.configure(text="TLS Connection: checking…")
        self._work("Connectivity", free_connectivity_check, self._tls_done)

    def connectivity_check(self):
        self.conn_status.configure(text="TLS Connection: checking…")
        self._work("Connectivity", free_connectivity_check, self._tls_done)

    def _tls_done(self, r):
        self.tls_result = r
        self.connectivity = r["tls"]
        cred = "Configured" if self.secrets.is_set else "Not configured"
        tls = f"Connected ({r['ca_source']}, {r.get('latency_ms')} ms)" if r["ok"] else f"Failed — {r['error_type']}"
        self.conn_status.configure(text=f"TLS Connection: {tls}\nAPI Credential: {cred}\nAPI Authentication: Unverified "
                                        "(checked only by a confirmed Live Experiment; nothing was billed)")
        self.update_nav_status()
        self.refresh_home_state()

    def _protocol_round(self) -> str:
        return "CALIBRATION_600" if self.v_round.get() == "CALIBRATION_600" and self.v_mode.get() != "CUSTOM" else "FRESH_1000"

    def _set_data(self, key: str, rows):
        self.data_rows[key] = rows
        self._write_status(self.data_status, [r for k in ("skillret", "model") for r in self.data_rows.get(k, [])])

    def verify_skillret(self):
        from ..datasets import check_skillret
        self._set_data("skillret", [("run", "SkillRet", "hashing files…")])
        from .. import protocols
        folder, rid = self.v_skillret.get(), self._protocol_round()
        self._work("SkillRet", lambda: check_skillret(folder, protocols.load(rid)),
                   lambda r: self._set_data("skillret", [("ok" if r["ok"] else "fail", f"SkillRet ({r.get('split')})", r["detail"])]
                                                + [("ok" if v == "VERIFIED" else "fail", "  " + k, v) for k, v in r["files"].items()]),
                   lambda text: self._set_data("skillret", [("fail", "SkillRet", "not verified: " + text)]))

    def verify_model(self):
        from ..datasets import check_model
        self._set_data("model", [("run", "Dense model", "hashing files…")])
        folder = self.v_model.get()
        self._work("Dense model", lambda: check_model(folder),
                   lambda r: self._set_data("model", [("ok" if r["ok"] else "warn" if r.get("needs_import") else "fail", "Dense model", r["detail"])]),
                   lambda text: self._set_data("model", [("fail", "Dense model", "not verified: " + text)]))

    def import_model(self):
        from ..datasets import import_model, default_model_dir
        if not messagebox.askyesno("Import model", f"Install the verified model into {tilde(default_model_dir())}?"):
            return

        def done(path):
            self.v_model.set(tilde(path))
            self.settings["model_dir"] = tilde(path)
            save_settings(self.settings)
            self._set_data("model", [("ok", "Dense model", f"imported to {tilde(path)}")])
        source = self.v_model.get()
        self._work("Import model", lambda: import_model(source, confirmed=True), done)

    def download(self, kind: str):
        from ..datasets import download_plan, download_file, default_skillret_dir, default_model_dir
        split = "train" if self.v_round.get() == "CALIBRATION_600" and kind == "skillret" else "test"
        items = download_plan(kind, split)
        total = sum(i["bytes"] or 0 for i in items)
        text = "\n".join(f"• {i['path']}  ({(i['bytes'] or 0) / 1e6:.1f} MB)" if i["bytes"] else f"• {i['path']}" for i in items)
        dest = default_skillret_dir() if kind == "skillret" else default_model_dir()
        if not messagebox.askyesno("Confirm Download",
                                   f"Source: {items[0]['source']}\nLicence: {items[0]['license']}\nDestination: {tilde(dest)}\n"
                                   f"Total: {total / 1e6:.1f} MB\n\n{text}\n\nFiles are SHA-256 verified. Download now?"):
            return

        def fn():
            for i in items:
                download_file(i["url"], dest / i["path"], i["sha256"], confirmed=True)
            if kind == "model":
                import shutil
                from ..datasets import MODEL_MANIFEST
                shutil.copyfile(MODEL_MANIFEST, dest / "manifest.json")
            return dest

        def done(path):
            (self.v_skillret if kind == "skillret" else self.v_model).set(tilde(path))
            self._set_data(kind, [("ok", kind, f"downloaded and verified: {tilde(path)}")])
        self._set_data(kind, [("run", kind, "downloading…")])
        self._work("Download", fn, done, lambda text: self._set_data(kind, [("fail", kind, "download failed: " + text)]))

    def build_config(self):
        from ..engine import RunConfig
        from ..budget import BudgetLimits

        def num(v, cast):
            v = v.get().strip()
            return cast(v) if v else None
        limits = BudgetLimits(max_requests=num(self.v_max_req, int), max_usd=self.v_max_usd.get().strip() or None,
                              max_minutes=num(self.v_max_min, float))
        custom = self.v_mode.get() == "CUSTOM"
        return RunConfig(provider_mode=self.v_provider.get(), experiment_mode=self.v_mode.get(),
                         round_id="FRESH_1000" if custom else self.v_round.get(), candidate_source=self.v_source.get(),
                         custom_task_count=int(self.v_custom_n.get()) if custom else None, custom_label=self.v_custom_label.get(),
                         skillret_dir=self.v_skillret.get() or None, model_dir=self.v_model.get() or None,
                         output_dir=self.v_output.get() or None, limits=limits)

    def review_plan(self, then=None, on_abort=None):
        from ..engine import plan
        from ..environment import missing_modules, run_modules
        self.plan_seq += 1
        seq = self.plan_seq
        try:
            cfg = self.build_config()
        except ValueError as exc:
            messagebox.showerror("Configuration", f"Invalid number: {exc}")
            if on_abort:
                on_abort()
            return
        remote = self.v_exec.get() == "REMOTE"
        #check this computer's packages before any work is started
        missing = missing_modules(run_modules(cfg.provider_mode, cfg.candidate_source, remote=remote))
        if missing:
            self._write_status(self.plan_text, [("fail", "Plan", "not computed: missing on this computer: " + ", ".join(missing))])
            self._lacks(missing)
            if on_abort:
                on_abort()
            return
        self._write_status(self.plan_text, [("run", "Plan", "computing…")])

        def failed(text):
            if seq == self.plan_seq:
                self._write_status(self.plan_text, [("fail", "Plan", "failed: " + text)])
            if on_abort:
                on_abort()

        def done(p):
            if seq == self.plan_seq:
                self._show_plan(cfg, p)
            if then:
                then(cfg, p)
        self._work("Plan", lambda: plan(cfg, remote=remote), done, failed)

    def _show_plan(self, cfg, p):
        fake = cfg.provider_mode == "FAKE"
        rows = [("info", "Execution", self.execution_target_text(selected=True)),
                ("info", "Candidates", CANDIDATE_TEXT.get(cfg.candidate_source, cfg.candidate_source))]
        for k, label in PLAN_LABELS.items():
            if k in p:
                if fake and k == "worst_case_usd":
                    label = "Simulated Worst-Case Expenditure (USD)"
                elif fake and k == "historical_mean_estimate_usd":
                    label = "Simulated Estimated Expenditure (USD)"
                rows.append(("info", label, str(p[k])))
        if "requests" in p:
            rows.append(("info", "Request Count (A / B)", f"{p['requests']['phase_a']} / {p['requests']['phase_b']}  total {p['requests']['total']}"))
        if fake:
            rows.append(("ok", "Actual API Expenditure", "0 USD (Fake Provider; separate simulated ledger)"))
        for prob in p.get("problems", []):
            rows.append(("fail", "Blocked", prob))
        if not p.get("problems"):
            rows.append(("ok", "Plan", "Ready" + (" — typed confirmation required" if cfg.provider_mode == "LIVE" else "")))
        self._write_status(self.plan_text, rows)

    def show_ledger(self):
        from ..engine import ledger_exposure, live_ledger_dir
        from ..budget import PROGRAMME_CAP_USD, cost_rows, historical_costs
        path = live_ledger_dir() / "programme.sqlite"
        exp = ledger_exposure(path)
        rows = [("info", "Execution", self.execution_target_text()),
                ("info", "Live Ledger", tilde(path) if path.exists() else "not created"),
                ("info", "Live Exposure (settled + reserved)", f"{exp} USD" if exp is not None else "unknown"),
                ("info", "Programme Cap", f"{PROGRAMME_CAP_USD} USD")]
        s = self.run_summary
        if s and s.get("provider_mode") == "FAKE":
            rows += [("info", "Last Fake Run: " + k, v) for k, v in cost_rows("FAKE", settled=s.get("settled_usd"))]
        elif s and s.get("provider_mode") == "LIVE":
            rows += [("info", "Last Live Run: " + k, v) for k, v in cost_rows("LIVE", settled=s.get("settled_usd"), reserved="0",
                                                                                unknown=s.get("unknown_usd"),
                                                                                max_usd=self.v_max_usd.get().strip() or None)]
        hist = historical_costs()
        rows += [("info", "Historical Research Expenditure", ", ".join(f"{k} {v} USD" for k, v in hist.items()) or "unknown"),
                 ("ok", "Actual API Expenditure (offline reproduction)", "0 USD")]
        self._write_status(self.budget_text, rows)

    def fake_demo(self):
        self.v_provider.set("FAKE")
        self.v_source.set("SYNTHETIC")
        self.show("Live Monitor")
        self.start_run()

    def start_run(self):
        #one launch at a time, blocked from the first click
        if self.running or self.starting:
            return
        if self.v_exec.get() == "REMOTE" and self.remote_job and self.remote_job.get("state") in (L.ACTIVE | L.UNRESOLVED):
            messagebox.showinfo("Remote run", "A remote run is active or its outcome is not known yet "
                                f"({L.STATE_TEXT.get(self.remote_job.get('state'), '?')}). Press Refresh first; runs are never sent twice.")
            return
        self.starting = True
        token = self.start_token = object()
        self.btn_start.configure(state="disabled")
        self.update_nav_status()
        self.persist()

        def go(cfg, p):
            if self.start_token is not token or not self.starting:
                return      #stale: this start was already aborted or launched
            if p.get("problems"):
                messagebox.showerror("Run blocked", "\n".join(p["problems"]))
                return self._start_aborted()
            key = None
            if cfg.provider_mode == "LIVE":
                if self.v_exec.get() == "REMOTE":
                    key = self._remote_credential()
                    if key is False:
                        return self._start_aborted()
                elif not self.secrets.is_set:
                    messagebox.showerror("Run blocked", "API Key Required (API Configuration).")
                    return self._start_aborted()
                phrase = self.ask_phrase(p)
                if phrase != p["confirmation_phrase"]:
                    messagebox.showinfo("Not confirmed", "Nothing was sent.")
                    return self._start_aborted()
                cfg.confirmation = phrase
            if self.v_exec.get() == "REMOTE":
                self._launch_remote(cfg, key)
            else:
                self._launch(cfg, p)

        def aborted():
            if self.start_token is token:
                self._start_aborted()
        self.review_plan(then=go, on_abort=aborted)

    def _start_aborted(self):
        self.starting = False
        self.start_token = None
        if not self.running:
            self.btn_start.configure(state="normal")
        self.update_nav_status()

    def ask_phrase(self, p) -> str | None:
        win = tk.Toplevel(self.root)
        win.title("Confirm Live Experiment")
        win.transient(self.root)
        win.grab_set()
        text = (f"Paid requests to the TypeSafe API.\n\nRound: {p['round_id']}  Tasks: {p['task_count']}\n"
                f"Worst-Case Cost: {p['worst_case_usd']} USD  (Estimated Cost {p.get('historical_mean_estimate_usd')} USD)\n"
                f"Request Limit: {p['dispatch_ceiling']}\n\n" + "\n".join(f"{k}: {v}" for k, v in p["budget_terms"].items())
                + f"\n\nType exactly:\n{p['confirmation_phrase']}")
        tk.Label(win, text=text, justify="left", wraplength=560).pack(padx=16, pady=12)
        var = tk.StringVar()
        e = tk.Entry(win, textvariable=var, width=60)
        e.pack(padx=16)
        e.focus_set()
        out = {"v": None}
        row = tk.Frame(win)
        row.pack(pady=10)
        tk.Button(row, text="Start Paid Run", command=lambda: (out.update(v=var.get().strip()), win.destroy())).pack(side="left", padx=6)
        tk.Button(row, text="Cancel", command=win.destroy).pack(side="left")
        self.root.wait_window(win)
        return out["v"]

    def _begin_monitor(self, cfg, *, remote: bool = False):
        from ..monitor import MonitorModel
        execution = self.execution_target_text(selected=True) if remote else "Local (this computer)"
        #frozen at submission: labels never follow later edits of the forms
        self.submitted = {"provider": cfg.provider_mode, "candidates": cfg.candidate_source, "execution": execution,
                          "experiment_mode": cfg.experiment_mode, "round_id": cfg.round_id, "tasks": cfg.custom_task_count,
                          "label": cfg.custom_label if cfg.experiment_mode == "CUSTOM" else None, "remote": remote}
        self.launch_token += 1
        self.monitor = MonitorModel()
        self.monitor.max_usd = cfg.limits.max_usd
        self.run_mode = cfg.provider_mode
        self.cancel = threading.Event()
        self.running, self.starting, self.start_token = True, False, None
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        c = THEMES[self.theme]
        self.banner.configure(text=self.banner_text(), bg=c["banner"], fg=c["fg"] if cfg.provider_mode == "FAKE" else c["fail"])
        self.show("Live Monitor")
        self.update_nav_status()
        return self.launch_token

    def banner_text(self) -> str:
        sub = self.submitted
        return (f"Provider: {PROVIDER_TEXT.get(sub['provider'], sub['provider'])}  ·  "
                f"Candidates: {CANDIDATE_TEXT.get(sub['candidates'], sub['candidates'])}  ·  Execution: {sub['execution']}")

    def _launch(self, cfg, p):
        from ..engine import run
        cfg.index_cache = bool(self.v_index_cache.get())
        token = self._begin_monitor(cfg)
        self.exec_location = "Local"

        def fn():
            return run(cfg, secrets=self.secrets, sink=lambda e: self.q.put(("event", token, e)), cancel=self.cancel)
        self._work("Run", fn, lambda summary: self._run_finished(summary, token))

    def stop_run(self):
        if self.remote_job and self.exec_location == "Remote":
            if messagebox.askyesno("Stop remote run", "Ask the server to stop this run? The request carries this job's own "
                                   "token; the run stops cooperatively and no other process is signalled."):
                self._work("Stop", lambda: self.remote.stop(self.remote_job), self._stop_answer)
            return
        if self.running and messagebox.askyesno("Stop run", "Stop after the current task?"):
            self.cancel.set()
            self.btn_stop.configure(state="disabled")

    def _run_finished(self, summary, token=None):
        if token is not None and token != self.launch_token:
            return
        self.running = self.starting = False
        self.start_token = None
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        if summary:
            self.run_summary = summary
            #drain queued events of this launch
            try:
                while True:
                    item = self.q.get_nowait()
                    if item[0] == "event":
                        self._deliver(item[1], item[2])
                    else:
                        self.q.put(item)
                        break
            except queue.Empty:
                pass
            if self.monitor is not None:
                self.monitor.finish(summary["receipt"])
            self.fill_results_from_run(summary)
        self.refresh_index_status()
        self._refresh_once = True
        self.update_nav_status()
        self.refresh_home_state()

    def _deliver(self, token, event):
        if token == self.launch_token and self.monitor is not None:
            self.monitor.apply(event)
        else:
            self.dropped_events += 1

    def replay_fixture(self):
        import gzip
        from ..monitor import MonitorModel, RunSpec
        path = RELEASE_ROOT / "tests/fixtures/fresh1000_events_sanitized.jsonl.gz"
        with gzip.open(path, "rt") as f:
            events = [json.loads(x) for x in f]
        receipt = json.loads((RELEASE_ROOT / "tests/fixtures/fresh1000_receipt_sanitized.json").read_text())
        self.monitor = MonitorModel(RunSpec(round_id="FRESH_1000", task_count=1000, kind="ONLINE_GATE_THEN_COMPLETION",
                                            run_id=receipt["run_id"], provider="REPLAY", request_cap=1000))
        self.monitor.replay = True
        for e in events:
            self.monitor.apply(e)
        self.monitor.finish(receipt)
        self.banner.configure(text="Replay — FRESH_1000 event log (no requests)",
                              bg=THEMES[self.theme]["banner"], fg=THEMES[self.theme]["fg"])
        self.refresh_monitor()

    def refresh_monitor(self):
        m = self.monitor
        if m is None:
            return
        self.update_nav_status()        #the sidebar and the monitor show the same state at the same time
        t = m.phase_totals()
        s = m.spec
        c = THEMES[self.theme]
        status = m.status
        job = self.remote_job if self.exec_location == "Remote" else None
        if job and job.get("state") != "RUNNING" and not (job.get("state") == "COMPLETED" and m.final):
            #the server's job state leads until events arrive, and again after the run
            status = self.run_state_text()
        ok = status in ("LIVE_COMPLETED", "TESTED_WITH_FAKE_PROVIDER") or status.startswith("Completed")
        bad = "UNKNOWN" in status.upper() or "FAIL" in status.upper() or "DISCONNECTED" in status.upper()
        self.m_status.configure(text=("[ OK ] " if ok else "[FAIL] " if bad else "[RUN ] ") + status, fg=c["ok"] if ok else c["fail"] if bad else c["accent"])
        if s:
            self.m_run.configure(text=f"{s.run_id}  |  {s.round_id}  |  {s.experiment_mode}  |  provider {s.provider}  |  model {s.model}")
        n = s.task_count if s else 0
        self._retrieval_bar(m)
        a = m.stages.get("A_ONLINE")
        if a or (s and s.kind == "ONLINE_GATE_THEN_COMPLETION"):
            done = a.completed if a else 0
            self._bar("a", 100 * done / n if n else 0, f"{done}/{n}  Jev {t['phase_a_jev_calls'] if t['phase_a_jev_calls'] is not None else '—'}  bypass {t['phase_a_bypass'] if t['phase_a_bypass'] is not None else '—'}")
            b = m.stages.get("B_COMPLETION")
            bt = b.total if b and b.total else None
            bd = b.completed if b else 0
            self._bar("b", 100 * bd / bt if bt else 0, f"{bd}/{bt if bt else '— (starts after Phase A)'}")
        elif s is None:
            #routing has not started yet: nothing is known about the phases
            self._bar("a", 0, "pending (starts after retrieval)")
            self._bar("b", 0, "pending (starts after Phase A)")
        else:
            self._bar("a", 0, "not used in this design")
            self._bar("b", 0, "not used in this design")
        p = m.stages.get("PAIRED")
        self._bar("paired", 100 * p.completed / n if p and n else 0, f"{p.completed}/{n}" if p else
                  "pending" if s is None else "not used in this design" if s.kind != "PAIRED_H0_H1" else "—")
        from ..budget import cost_rows
        from ..monitor import memory_text, gpu_text, retrieval_text
        r = m.resource
        cpu = r.get("cpu_percent_interval_avg")
        final = m.final or {}
        rows = [("info", "Execution", self.execution_target_text()), ("info", "Run State", self.run_state_text()),
                ("info", "Request Count", f"{t['total_physical']}" + (f" / limit {s.request_cap}" if s and s.request_cap else ""))]
        provider = s.provider if s else None
        if provider in ("FAKE", "LIVE"):
            rows += [("info", k, v) for k, v in cost_rows(provider, settled=m.ledger.get("settled_usd", final.get("settled_usd")),
                                                         reserved=m.ledger.get("reserved_usd"),
                                                         unknown=m.ledger.get("unknown_usd", final.get("unknown_usd")), max_usd=m.max_usd)]
        elif provider == "REPLAY":
            rows += [("info", "Historical Research Expenditure", f"{final.get('settled_usd', 'unknown')} USD (recorded run)"),
                     ("info", "Actual API Expenditure", "0 USD (replay)")]
        where = "server worker" if (getattr(self, "submitted", None) or {}).get("remote") else "this process"
        rows += [("info", "CPU", f"{cpu:.0f}% ({where})" if isinstance(cpu, (int, float)) else "—"),
                 ("info", "Memory", (memory_text(r) + (" (server)" if where == "server worker" else "")) if r else "—")]
        if r.get("gpus"):
            rows.append(("info", "GPU / VRAM", "; ".join(gpu_text(g) for g in r["gpus"])))
        rows += [("info", "Elapsed", "— (replay)" if getattr(m, "replay", False) else f"{time.time() - m.started:.0f} s"),
                 ("info", "Events stale / duplicate / foreign", f"{t['stale_events']} / {t['duplicate_events']} / {t['foreign_events']}")]
        for stage, x in m.retrieval.items():
            if stage != "Index":
                rows.append(("ok" if x.get("state") == "complete" else "run", "  " + stage, retrieval_text(stage, x).split(": ", 1)[1]))
        if m.final_problems:
            rows.append(("fail", "Receipt problems", ", ".join(m.final_problems)))
        if m.final:
            rows.append(("ok" if ok else "fail", "Reconciled", str(m.final.get("reconciled"))))
        self._write_status(self.m_stats, rows)

    def _bar(self, key, pct, text):
        bar, val = self.bars[key]
        if str(bar.cget("mode")) == "indeterminate":
            bar.stop()
            bar.configure(mode="determinate")
        bar["value"] = max(0, min(100, pct))
        val.configure(text=text)

    def _retrieval_bar(self, m):
        """Current retrieval stage with real counts; an indeterminate bar when no count exists."""
        from ..monitor import retrieval_fraction, retrieval_text
        stages = [(k, v) for k, v in m.retrieval.items() if k != "Index"]
        bar, val = self.bars["rag"]
        if not stages:
            if m.rag.get("complete") == "complete":
                return self._bar("rag", 100, "complete")
            return self._bar("rag", 0, ("synthetic candidates" if m.rag else "—"))
        if all(v.get("state") == "complete" for _, v in stages):
            idx = m.retrieval.get("Index", {})
            return self._bar("rag", 100, "complete" + (f" [index {idx['cache']}]" if idx.get("cache") else ""))
        stage, cur = next(((k, v) for k, v in reversed(stages) if v.get("state") != "complete"), stages[-1])
        frac = retrieval_fraction(cur)
        if frac is None:
            if str(bar.cget("mode")) != "indeterminate":
                bar.configure(mode="indeterminate")
                bar.start(40)
            val.configure(text=retrieval_text(stage, cur))
        else:
            self._bar("rag", 100 * frac, retrieval_text(stage, cur))

    def _lacks(self, names) -> bool:
        """Show what this python lacks; nothing is installed."""
        from ..environment import missing_modules, missing_text
        gone = missing_modules(names)
        if gone:
            messagebox.showerror("Missing dependency", tilde_text(missing_text(gone)))
        return bool(gone)

    def run_offline(self):
        from ..environment import CORE_MODULES
        from ..offline import reproduce
        if self._lacks(CORE_MODULES):
            return
        self.show("Results")
        self.results_note.configure(text="Offline Reproduction: Running…")

        def done(res):
            self.offline_result = res
            self.fill_results_offline(res)
        self._work("Offline reproduction", reproduce, done,
                   lambda text: self.results_note.configure(text="Offline Reproduction: failed (see the error message)"))

    def fill_results_offline(self, res):
        from ..offline import headline
        self.tree.delete(*self.tree.get_children())
        h = headline(res)
        ev = "HISTORICAL (recomputed)"
        for k, v in h.items():
            if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
                for sub, x in v.items():
                    self.tree.insert("", "end", values=(f"{k} @ {sub}", display_value(x), ev))
            else:
                self.tree.insert("", "end", values=(k, display_value(v), ev))
        for rid, r in res["rounds"].items():
            for chk in r["checks"]:
                name = chk["check"].split(" (")[0]
                self.tree.insert("", "end", values=(f"[{rid}] {name}", chk["status"], "reproduction check"))
            for chk in r.get("property_checks", []):
                self.tree.insert("", "end", values=(f"[{rid}] {chk['check'].split(':')[0]}", chk["status"], "proposition premise"))
        self.results_note.configure(text=f"Offline Reproduction: {res['status']} ({res['checks_passed']}/{res['checks_total']} checks). "
                                         "Evidence: HISTORICAL.")

    def fill_results_from_run(self, s):
        self.tree.delete(*self.tree.get_children())
        ev = s.get("evidence_class", "?")
        sub = getattr(self, "submitted", None) or {}
        self.tree.insert("", "end", values=("execution", self.execution_target_text(), ev))
        if sub.get("candidates"):
            self.tree.insert("", "end", values=("candidates", CANDIDATE_TEXT.get(sub["candidates"], sub["candidates"]), ev))
        for k in ("status", "round_id", "experiment_mode", "provider_mode", "reconciled", "physical_requests", "stage_a_physical_requests",
                  "tasks_completed", "settled_usd", "unknown_usd", "error", "postprocess_error", "run_dir"):
            self.tree.insert("", "end", values=(k, tilde(s.get(k)) if k == "run_dir" else s.get(k), ev))
        conf = Path(s["run_dir"]) / "execution" / "confirmatory_analysis.json"
        if conf.is_file():
            a = json.loads(conf.read_text())
            d = a["descriptive"]
            for k in ("always_rag_hit", "always_jev_hit", "online_agreement_gate_hit", "oracle_two_action"):
                self.tree.insert("", "end", values=(k, d[k], ev))
        self.results_note.configure(text=f"Run {s['run_id']}: {s['status']}. Evidence: {ev}. Execution: {self.execution_target_text()}")

    def export_figures(self):
        if not self.offline_result:
            messagebox.showinfo("Export", "Run the offline reproduction first.")
            return
        from ..figures import generate_offline
        if self._lacks(("matplotlib",)):
            return
        folder = Path(self.v_output.get()).expanduser() / ("figures-" + time.strftime("%Y%m%d-%H%M%S"))
        self._work("Export figures", lambda: generate_offline(self.offline_result, folder),
                   lambda r: messagebox.showinfo("Export", f"{len(r['files'])} files written to\n{tilde(r['directory'])}"))

    def export_tables(self):
        if not self.offline_result:
            messagebox.showinfo("Export", "Run the offline reproduction first.")
            return
        from ..figures import export_tables
        folder = Path(self.v_output.get()).expanduser() / ("tables-" + time.strftime("%Y%m%d-%H%M%S"))
        self._work("Export tables", lambda: export_tables(self.offline_result, folder),
                   lambda r: messagebox.showinfo("Export", f"{len(r)} files written to\n{tilde(folder)}"))

    def open_last_run(self):
        if self.run_summary:
            open_folder(self.run_summary["run_dir"])
        else:
            messagebox.showinfo("Results", "No run in this session yet.")

    def on_close(self):
        if self.running and self.exec_location == "Local" and not messagebox.askyesno("Quit", "A run is in progress. Stop and quit?"):
            return
        if not self.release_remote_run():
            return
        self.cancel.set()
        try:
            self.persist()
        except Exception:  # noqa: BLE001
            pass
        self.secrets.clear()
        self.root.destroy()


def launch(args=None) -> int:
    from ..secrets_store import install_global_redaction
    install_global_redaction()
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0
