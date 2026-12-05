"""Window behaviour of remote runs with a scripted remote (no ssh, no network)."""
import json
import shutil
import threading
import time
import types
from pathlib import Path

import pytest

tk = pytest.importorskip("tkinter")

from jevbah_public.remote import lifecycle as L  # noqa: E402
from jevbah_public.remote.ssh import ServerConfig  # noqa: E402

HOST = "server.example.org"
TARGET = f"Remote — {HOST} (Persistent SSH)"
TOKEN = "gui-stop-token-should-never-show"


@pytest.fixture(scope="module")
def events(tmp_path_factory):
    """Events of a real local Fake run (10 tasks); the scripted remote replays them."""
    from jevbah_public.engine import RunConfig, run
    out = tmp_path_factory.mktemp("events")
    s = run(RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=10, candidate_source="SYNTHETIC",
                      output_dir=str(out)))
    lines = (Path(s["run_dir"]) / "events.jsonl").read_text().splitlines()
    return [json.loads(x) for x in lines], s


class ScriptedRemote:
    """Replays server states; each sync takes the next step."""

    def __init__(self, events, steps, start_delay=0.0):
        self.cfg = ServerConfig(hostname=HOST, remote_dir="/srv/alice/jevbah", process_mode="persistent_ssh")
        self.events, self.steps, self.start_delay = events, list(steps), start_delay
        self.starts, self.pos, self.syncs = 0, 0, 0
        self.ssh = types.SimpleNamespace(multiplex=False)
        self.last_job = None

    def start(self, cfg, session_key=None):
        self.starts += 1
        time.sleep(self.start_delay)
        self.job = {"job_id": "20261204t000000-guitest1", "state": "SUBMITTED", "process_mode": "persistent_ssh",
                    "milestones": ["JOB_CREATED"], "stop_token": TOKEN, "offset": 0, "started_utc": "now"}
        self.last_job = self.job
        return self.job

    def sync(self, job, sink=None, mirror=None):
        self.syncs += 1
        state, upto, milestones, extra = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        for e in self.events[self.pos:upto]:
            sink(e)
        n, self.pos = max(0, upto - self.pos), max(self.pos, upto)
        job["milestones"] = list(milestones)
        if L.allowed(job["state"], state):
            job["state"] = state
        job.update(extra)
        return {"status": {"state": state}, "events": n, "more": False, "state": job["state"], "foreign": 0}

    def poll(self, job):
        return []

    def connected_run(self, job):
        return job.get("state") in L.ACTIVE

    def stop(self, job):
        return {"ok": True, "delivered": "control+cooperative"}

    def disconnect(self, job):
        pass


@pytest.fixture(scope="module")
def app(tmp_path_factory, tk_root):
    tmp = tmp_path_factory.mktemp("rgui")
    mp = pytest.MonkeyPatch()
    mp.setenv("JEVBAH_HOME", str(tmp / "home"))
    mp.setenv("JEVBAH_OUTPUT", str(tmp / "runs"))
    #settings written by rc4: no process mode
    (tmp / "home").mkdir()
    (tmp / "home" / "settings.json").write_text(json.dumps({"execution_mode": "REMOTE", "output_dir": str(tmp / "runs"),
                                                            "server": {"hostname": HOST, "port": 2222, "username": "alice",
                                                                       "remote_dir": "/srv/alice/jevbah", "scheduler": "none",
                                                                       "cpu_threads": 1, "credential_mode": "none"}}))
    from tkinter import messagebox
    shown = []
    mp.setattr(messagebox, "showerror", lambda *a, **k: shown.append(a))
    mp.setattr(messagebox, "showinfo", lambda *a, **k: shown.append(a))
    mp.setattr(messagebox, "askyesno", lambda *a, **k: True)
    from jevbah_public.gui.app import App
    a = App(tk_root)
    a.shown = shown
    yield a
    a.dispose()
    mp.undo()


def pump(app, cond, seconds=60):
    t = time.time()
    while time.time() - t < seconds and not cond():
        app.root.update()
        time.sleep(0.02)
    return cond()


def use(app, remote):
    app.remote = remote
    app._remote = lambda quiet=False: remote
    app.remote_job = None
    app.running = app.starting = False
    app.btn_start.configure(state="normal")


def text(widget):
    return widget.get("1.0", "end")


def launch(app, source, n="10"):
    app.v_exec.set("REMOTE")
    app.v_provider.set("FAKE")
    app.v_mode.set("CUSTOM")
    app.v_custom_n.set(n)
    app.v_source.set(source)
    app.start_run()


def test_rc4_settings_are_migrated_and_the_choice_is_shown(app):
    assert app.sv["process_mode"].get() == "persistent_ssh"
    assert "Set automatically" in app.mode_status.cget("text")
    assert (app.sv["hostname"].get(), app.sv["port"].get(), app.sv["username"].get()) == (HOST, "2222", "alice")
    cfg = app.server_config()
    assert cfg.mode == "persistent_ssh" and cfg.scheduler == "none"
    app.sv["process_mode"].set("slurm")
    app._mode_changed()
    assert all(str(w.cget("state")) != "disabled" for w in app._slurm_widgets)
    assert app.server_config().scheduler == "slurm"
    app.sv["process_mode"].set("persistent_ssh")
    app._mode_changed()
    assert all(str(w.cget("state")) == "disabled" for w in app._slurm_widgets)


def test_skillret_remote_run_is_labelled_and_tracked_consistently(app, events):
    evs, summary = events
    run_started = next(i for i, e in enumerate(evs) if e.get("event") == "run_started")
    final = {"state": "COMPLETED", "exit": {"status": "TESTED_WITH_FAKE_PROVIDER"}}
    remote = ScriptedRemote(evs, [("STARTING", 0, ["JOB_CREATED", "WORKER_ENTERED", "ENVIRONMENT_READY"], {}),
                                  ("RUNNING", run_started, ["JOB_CREATED", "WORKER_ENTERED", "ENGINE_STARTED"], {}),
                                  ("COMPLETED", len(evs), list(L.MILESTONES), final)])
    use(app, remote)
    launch(app, "SKILLRET_LOCAL")
    assert pump(app, lambda: remote.starts == 1 and app.remote_job is not None, 60)
    banner = app.banner.cget("text")
    assert "SkillRet" in banner and "SYNTHETIC" not in banner and TARGET in banner
    #before routing starts the phases are pending, not absent
    assert pump(app, lambda: app.remote_job.get("state") == "STARTING", 30)
    app.refresh_monitor()
    assert "pending" in app.bars["a"][1].cget("text") and "pending" in app.bars["b"][1].cget("text")
    assert "not used" not in app.bars["a"][1].cget("text")
    assert "Worker initializing" in app.m_status.cget("text") and "Running" not in app.m_status.cget("text")
    assert pump(app, lambda: app.remote_job.get("state") == "COMPLETED" and not app.running, 60)
    app.refresh_monitor()
    t = app.monitor.phase_totals()
    assert f"10/10" in app.bars["a"][1].cget("text") and t["phase_a_decisions"] == 10
    for where in (app.nav_status.cget("text"), text(app.m_stats), text(app.plan_text)):
        assert TARGET in where, where
    app.show_ledger()
    assert TARGET in text(app.budget_text)
    app.fill_results_from_run({**summary, "run_dir": summary["run_dir"]})
    rows = {app.tree.item(i)["values"][0]: app.tree.item(i)["values"][1] for i in app.tree.get_children()}
    assert rows["execution"] == TARGET and rows["candidates"].startswith("SkillRet")
    assert "Completed" in app.nav_status.cget("text") and "Completed" in app.m_status.cget("text")
    assert str(app.btn_start.cget("state")) == "normal" and str(app.btn_stop.cget("state")) == "disabled"
    stats = text(app.m_stats)
    assert "Actual API Expenditure" in stats and "Simulated Expenditure" in stats and "Actual API Cost" not in stats
    assert "Simulated Worst-Case Expenditure" in text(app.plan_text)
    assert app.monitor.foreign_events == 0 and app.monitor.duplicate_events == 0


def test_synthetic_run_is_labelled_synthetic(app, events):
    evs, _ = events
    remote = ScriptedRemote(evs, [("COMPLETED", len(evs), list(L.MILESTONES), {"exit": {"status": "TESTED_WITH_FAKE_PROVIDER"}})])
    use(app, remote)
    launch(app, "SYNTHETIC")
    assert pump(app, lambda: remote.starts == 1 and app.remote_job is not None, 60)
    assert "SYNTHETIC" in app.banner.cget("text") and "SkillRet" not in app.banner.cget("text")
    assert pump(app, lambda: not app.running, 60)


def test_unknown_is_never_shown_as_running_and_blocks_a_new_start(app, events):
    evs, _ = events
    remote = ScriptedRemote(evs, [("UNKNOWN", 0, ["JOB_CREATED", "WORKER_ENTERED"],
                                   {"detail": "no heartbeat for 40 s and no exit record"})])
    remote.connected_run = lambda job: False
    use(app, remote)
    launch(app, "SYNTHETIC")
    assert pump(app, lambda: app.remote_job is not None and app.remote_job["state"] == "UNKNOWN" and not app.running, 60)
    app.refresh_monitor()
    for shown in (app.nav_status.cget("text"), app.m_status.cget("text")):
        assert "Unknown" in shown and "Running" not in shown, shown
    run_rows = [x for x in text(app.m_stats).splitlines() if "Execution" in x or "Run State" in x]
    assert run_rows and not any("Running" in x for x in run_rows)
    assert "never resubmitted" in app.m_run.cget("text")
    app.start_run()
    app.root.update()
    assert remote.starts == 1, "an unresolved run blocks a second start"


def test_one_launch_per_click_and_the_window_stays_responsive(app, events):
    evs, _ = events
    remote = ScriptedRemote(evs, [("COMPLETED", len(evs), list(L.MILESTONES), {"exit": {"status": "TESTED_WITH_FAKE_PROVIDER"}})],
                            start_delay=1.5)
    use(app, remote)
    ticks = []
    app.schedule(200, lambda: ticks.append(remote.starts and remote.last_job is None))
    launch(app, "SYNTHETIC")
    launch(app, "SYNTHETIC")
    pump(app, lambda: False, 0.4)
    #not yet accepted by the server: every place says submitting, none running
    assert app.remote_job is None
    app.refresh_monitor()
    for shown in (app.nav_status.cget("text"), app.m_status.cget("text"), text(app.m_stats)):
        assert "Running" not in shown, shown
    assert "Run: Submitting" in app.nav_status.cget("text")
    assert pump(app, lambda: app.remote_job is not None, 60)
    assert remote.starts == 1 and ticks, "the timer fired while the submission was still in progress"
    assert pump(app, lambda: not app.running, 60)


def test_foreign_events_do_not_mix_into_a_run(app, events):
    evs, _ = events
    rid = next(e["run_id"] for e in evs if e.get("run_id"))
    mixed = evs[:5] + [dict(evs[4], run_id="public-someone-else", seq=999)] + evs[5:]
    remote = ScriptedRemote(mixed, [("COMPLETED", len(mixed), list(L.MILESTONES), {"exit": {"status": "TESTED_WITH_FAKE_PROVIDER"}})])
    use(app, remote)
    launch(app, "SYNTHETIC")
    assert pump(app, lambda: app.remote_job is not None and not app.running, 60)
    app.refresh_monitor()
    assert app.monitor.spec.run_id == rid and app.monitor.foreign_events == 1


def test_download_works_without_touching_the_window_from_its_thread(app, events, tmp_path):
    evs, summary = events
    final = {"state": "COMPLETED", "exit": {"status": "TESTED_WITH_FAKE_PROVIDER"}, "run_id": summary["run_id"]}
    remote = ScriptedRemote(evs, [("COMPLETED", len(evs), list(L.MILESTONES), final)])
    use(app, remote)
    launch(app, "SYNTHETIC")
    assert pump(app, lambda: (app.remote_job or {}).get("state") == "COMPLETED" and not app.running, 60)
    app.refresh_monitor()
    assert "(this process)" not in text(app.m_stats), "resources of a remote run belong to the server worker"
    report = app.diagnostic_report()
    assert "Run state: Completed" in report and "Monitor: RUNNING" not in report, report
    assert "final receipt not downloaded yet" in report

    def download(job, folder):
        assert threading.current_thread() is not threading.main_thread()
        dest = folder / f"remote-{job['job_id']}"
        shutil.copytree(summary["run_dir"], dest / summary["run_id"])
        job["download_guard"] = {"files_checked": 3, "reconciled": True}
        return dest

    remote.download = download
    app.v_output.set(str(tmp_path / "dl"))
    app.run_summary = None
    before = len(app.shown)
    #no mainloop here, so a window access from the worker thread would fail
    app.remote_download()
    assert pump(app, lambda: app.run_summary is not None or len(app.shown) > before, 60)
    assert app.run_summary is not None and app.run_summary["run_id"] == summary["run_id"], app.shown[before:]
    assert app.shown[-1][0] == "Download Results" and "match the server" in app.shown[-1][1]


def test_diagnostic_report_is_sanitized(app):
    home = str(Path.home())
    app.exec_location = "Remote"
    app.remote_job = {"job_id": "20261204t000000-diag0001", "state": "FAILED", "process_mode": "persistent_ssh", "stop_token": TOKEN,
                      "milestones": ["JOB_CREATED", "WORKER_ENTERED"],
                      "exit": {"status": "FAILED", "error_type": "ImportError", "error": f"no module at {home}/x",
                               "traceback": f'File "{home}/lib/x.py", line 1'}}
    report = app.diagnostic_report()
    assert "20261204t000000-diag0001" in report and "ImportError" in report and "WORKER_ENTERED" in report
    assert TOKEN not in report and home not in report
    win = app.show_diagnostic_report()
    app.root.update()
    win.destroy()


def test_pages_fit_the_smallest_window(app):
    app.root.deiconify()
    app.root.geometry("980x640")
    app.root.update()
    try:
        for name in app.PAGES:
            app.show(name)
            app.root.update()
            width = app.page_canvas[name].winfo_width()
            assert app.page_inner[name].winfo_reqwidth() <= width, (name, app.page_inner[name].winfo_reqwidth(), width)
    finally:
        app.root.withdraw()
