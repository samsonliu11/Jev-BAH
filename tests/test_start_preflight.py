"""Dependency preflight and the plan / start state of the window (no network, no paid requests)."""
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from jevbah_public import RELEASE_ROOT
from jevbah_public import environment as env
from jevbah_public.remote import lifecycle as L
from jevbah_public.remote.ssh import RemoteError, ServerConfig

HOST = "server.example.org"
PLAN_OK = {"round_id": "FRESH_1000", "task_count": 3, "problems": []}


def hide(monkeypatch, *names):
    """This python behaves as if the named packages were not installed."""
    real = importlib.util.find_spec
    fake = types.SimpleNamespace(util=types.SimpleNamespace(find_spec=lambda m, *a: None if m in names else real(m, *a)))
    monkeypatch.setattr(env, "importlib", fake)


#dependency rules

def test_lightweight_runs_need_only_the_core_packages():
    core = env.CORE_MODULES
    assert env.run_modules("FAKE", "SYNTHETIC") == core
    assert set(env.run_modules("FAKE", "SKILLRET_LOCAL")) == set(core) | {"sentence_transformers", "torch"}
    assert "typesafe_sdk" in env.run_modules("LIVE", "SYNTHETIC") and "typesafe_sdk" not in env.run_modules("FAKE", "SYNTHETIC")
    #a remote run only plans here; the server needs the run's packages
    assert env.run_modules("LIVE", "SKILLRET_LOCAL", remote=True) == core
    assert set(env.server_run_modules("LIVE", "SKILLRET_LOCAL")) == set(core) | {"sentence_transformers", "torch", "typesafe_sdk"}
    assert env.server_run_modules("FAKE", "SYNTHETIC") == core


def test_missing_modules_imports_nothing_and_names_the_install_step():
    before = set(sys.modules)
    assert env.missing_modules(("json", "jevbah_no_such_package_x1")) == ["jevbah_no_such_package_x1"]
    assert "jevbah_no_such_package_x1" not in sys.modules and set(sys.modules) - before <= {"jevbah_no_such_package_x1"}
    text = env.missing_text(["numpy"])
    assert text.startswith("LOCAL_DEPENDENCIES_MISSING: numpy") and "./install.sh (" in text and "Nothing was started" in text
    dense = env.missing_text(["torch"])
    assert "./install.sh --realdata" in dense and "install.bat realdata" in dense


def test_cli_refuses_offline_and_fake_runs_without_numpy(monkeypatch, capsys, tmp_path):
    from jevbah_public.cli import main
    hide(monkeypatch, "numpy")
    assert main(["--offline", "--no-color", "--output", str(tmp_path)]) == 2
    assert main(["--fake-demo", "--tasks", "3", "--no-color", "--output", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert out.count("LOCAL_DEPENDENCIES_MISSING: numpy") == 2 and "./install.sh" in out
    assert not any(tmp_path.iterdir()), "nothing may be written when a dependency is missing"
    #figures need matplotlib only for the offline reproduction
    monkeypatch.undo()
    hide(monkeypatch, "matplotlib")
    assert main(["--offline", "--no-color", "--output", str(tmp_path)]) == 2
    assert "LOCAL_DEPENDENCIES_MISSING: matplotlib" in capsys.readouterr().out


def _stub(path: Path, extra: str = ""):
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" {extra} "$@"\n')
    path.chmod(0o755)


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="launch.sh needs bash")
def test_launcher_prefers_a_python_with_the_packages_and_warns_otherwise(tmp_path):
    rel = tmp_path / "release"
    rel.mkdir()
    for name in ("launch.sh", "run.py"):
        shutil.copy2(RELEASE_ROOT / name, rel / name)
    shutil.copytree(RELEASE_ROOT / "jevbah_public", rel / "jevbah_public", ignore=shutil.ignore_patterns("__pycache__"))
    bare, full = tmp_path / "bare", tmp_path / "full"
    bare.mkdir()
    full.mkdir()
    #a supported python without site-packages, like a bare system python
    for name in ("python3.12", "python3.11", "python3.10", "python3"):
        _stub(bare / name, "-S")
    _stub(full / "python3.10")
    #only these interpreters are visible; the launcher also needs dirname
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "dirname").symlink_to(shutil.which("dirname"))
    bash = shutil.which("bash")
    run_env = {"PATH": f"{bare}:{tools}", "JEVBAH_HOME": str(tmp_path / "home"), "PYTHONDONTWRITEBYTECODE": "1"}

    r = subprocess.run([bash, str(rel / "launch.sh"), "--version"], capture_output=True, text=True, env=run_env, timeout=120)
    assert r.returncode == 0 and "1.0.0rc5" in r.stdout
    assert "lacks: numpy" in r.stderr and "./install.sh" in r.stderr and "experiments are blocked" in r.stderr
    r = subprocess.run([bash, str(rel / "launch.sh"), "--offline", "--no-color", "--output", str(tmp_path / "out")],
                       capture_output=True, text=True, env=run_env, timeout=120)
    assert r.returncode == 2 and "LOCAL_DEPENDENCIES_MISSING: numpy" in r.stdout and not (tmp_path / "out").exists()

    #a later supported python with the packages is chosen without a warning
    for name in ("python3.11", "python3.10", "python3"):
        (bare / name).unlink()
    run_env["PATH"] = f"{bare}:{full}:{tools}"
    r = subprocess.run([bash, str(rel / "launch.sh"), "--version"], capture_output=True, text=True, env=run_env, timeout=120)
    assert r.returncode == 0 and "1.0.0rc5" in r.stdout and r.stderr == ""

    #a .venv without the packages is used, with a warning
    venv = rel / ".venv" / "bin"
    venv.mkdir(parents=True)
    _stub(venv / "python", "-S")
    r = subprocess.run([bash, str(rel / "launch.sh"), "--version"], capture_output=True, text=True, env=run_env, timeout=120)
    assert r.returncode == 0 and "The .venv lacks: numpy" in r.stderr


#window (tk_root skips these without a display)


class Gate:
    """Plan function whose calls wait until the test releases them, in any order."""

    def __init__(self):
        self.calls, self.lock = [], threading.Lock()

    def __call__(self, cfg, remote=False):
        ev, box = threading.Event(), {"cfg": cfg, "remote": remote}
        with self.lock:
            self.calls.append((ev, box))
        if not ev.wait(60):
            raise TimeoutError("plan never released")
        if "exc" in box:
            raise box["exc"]
        return dict(box["result"])

    def release(self, i, result=PLAN_OK, exc=None):
        ev, box = self.calls[i]
        box.update(exc=exc) if exc is not None else box.update(result=result)
        ev.set()


class StubRemote:
    """Remote whose start fails before submission, ends unconfirmed, or completes at once."""

    def __init__(self, fail=None, uncertain=False):
        self.cfg = ServerConfig(hostname=HOST, remote_dir="/srv/alice/jevbah", process_mode="persistent_ssh")
        self.ssh = types.SimpleNamespace(multiplex=False)
        self.fail, self.uncertain, self.starts, self.last_job = fail, uncertain, 0, None

    def start(self, cfg, session_key=None):
        self.starts += 1
        self.last_job = None
        if self.fail:
            raise RemoteError(self.fail)
        job = {"job_id": f"20261205t00000{self.starts}-stub", "process_mode": "persistent_ssh", "stop_token": "s" * 48,
               "offset": 0, "started_utc": "now"}
        if self.uncertain:
            job.update(state="UNKNOWN", milestones=[], error="START_UNCONFIRMED: connection closed")
            self.last_job = job
            raise RemoteError("START_UNCONFIRMED: connection closed")
        job.update(state="COMPLETED", milestones=list(L.MILESTONES), exit={"status": "TESTED_WITH_FAKE_PROVIDER"})
        self.last_job = job
        return job

    def sync(self, job, sink=None, mirror=None):
        return {"status": {"state": job["state"]}, "events": 0, "more": False, "state": job["state"], "foreign": 0}

    def connected_run(self, job):
        return False

    def poll(self, job):
        return []

    def disconnect(self, job):
        pass


@pytest.fixture(scope="module")
def app(tmp_path_factory, tk_root):
    tmp = tmp_path_factory.mktemp("startgui")
    mp = pytest.MonkeyPatch()
    mp.setenv("JEVBAH_HOME", str(tmp / "home"))
    mp.setenv("JEVBAH_OUTPUT", str(tmp / "runs"))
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


@pytest.fixture
def gate(app, monkeypatch):
    """Fresh window state, a gated plan and a launch recorder (no engine run)."""
    import jevbah_public.engine as E
    g = Gate()
    monkeypatch.setattr(E, "plan", g)
    g.launched = []

    def launch(cfg, p):
        g.launched.append(cfg)
        token = app._begin_monitor(cfg)
        app.exec_location = "Local"
        app._work("Run", lambda: None, lambda _: app._run_finished(None, token))
    monkeypatch.setattr(app, "_launch", launch)
    pump(app, lambda: False, 0.2)
    app.shown.clear()
    app.remote, app.remote_job = None, None
    app.running = app.starting = False
    app.btn_start.configure(state="normal")
    app.v_exec.set("LOCAL")
    app.v_provider.set("FAKE")
    app.v_mode.set("CUSTOM")
    app.v_custom_n.set("3")
    app.v_source.set("SYNTHETIC")
    yield g
    for ev, box in g.calls:      #never leave a worker waiting
        if not ev.is_set():
            box["exc"] = RuntimeError("test ended")
            ev.set()
    pump(app, lambda: not app.running and not app.starting, 10)


def pump(app, cond, seconds=30):
    t = time.time()
    while time.time() - t < seconds and not cond():
        app.root.update()
        time.sleep(0.02)
    return cond()


def pane(app):
    return app.plan_text.get("1.0", "end")


def idle(app):
    """The window accepts a new start: nothing pending, Start enabled, no submitting state."""
    return (not app.starting and not app.running and str(app.btn_start.cget("state")) == "normal"
            and "Submitting" not in app.nav_status.cget("text"))


def use_remote(app, monkeypatch, remote):
    app.v_exec.set("REMOTE")
    app.remote = remote
    monkeypatch.setattr(app, "_remote", lambda quiet=False: remote)


def test_missing_numpy_blocks_start_before_any_work_and_restores_the_window(app, gate, monkeypatch):
    hide(monkeypatch, "numpy")
    app.start_run()
    pump(app, lambda: False, 0.3)
    assert gate.calls == [] and gate.launched == []
    assert idle(app)
    assert "missing on this computer: numpy" in pane(app) and "computing" not in pane(app)
    title, msg = app.shown[-1][:2]
    assert title == "Missing dependency" and "numpy" in msg and "./install.sh" in msg and "Nothing was started" in msg
    #review plan reports the same and starts nothing
    app.review_plan()
    assert gate.calls == [] and "missing on this computer: numpy" in pane(app)


def test_optional_packages_are_required_only_where_they_are_used(app, gate, monkeypatch):
    hide(monkeypatch, "sentence_transformers", "torch", "typesafe_sdk")
    app.v_source.set("SKILLRET_LOCAL")
    app.review_plan()
    assert gate.calls == [] and "sentence_transformers, torch" in pane(app)
    assert "--realdata" in app.shown[-1][1]
    app.v_source.set("SYNTHETIC")
    app.v_provider.set("LIVE")
    app.review_plan()
    assert gate.calls == [] and "typesafe_sdk" in pane(app)
    #fake synthetic runs need neither the dense packages nor the sdk
    app.v_provider.set("FAKE")
    app.review_plan()
    assert pump(app, lambda: len(gate.calls) == 1)
    gate.release(0)
    assert pump(app, lambda: "Ready" in pane(app))
    #a remote skillret run computes only its plan here
    app.v_exec.set("REMOTE")
    app.v_source.set("SKILLRET_LOCAL")
    app.review_plan()
    assert pump(app, lambda: len(gate.calls) == 2) and gate.calls[1][1]["remote"] is True
    gate.release(1)
    assert pump(app, lambda: "Ready" in pane(app))


def test_start_then_review_plan_with_failing_plans_restores_the_window(app, gate):
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    app.review_plan()                 #clicked while the start's plan is computing
    assert pump(app, lambda: len(gate.calls) == 2)
    assert app.starting and str(app.btn_start.cget("state")) == "disabled"
    gate.release(0, exc=ModuleNotFoundError("No module named 'numpy'"))
    gate.release(1, exc=ModuleNotFoundError("No module named 'numpy'"))
    assert pump(app, lambda: idle(app)), "start stayed pending after its plan failed"
    assert "computing" not in pane(app) and "failed" in pane(app)
    assert gate.launched == []
    assert any(t == "Plan" and "./install.sh" in m for t, m, *_ in app.shown)


def test_start_then_review_plan_launches_once_with_the_start_plan(app, gate):
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    app.review_plan()
    assert pump(app, lambda: len(gate.calls) == 2)
    gate.release(1, exc=RuntimeError("review failed"))    #the review's failure does not end the start
    pump(app, lambda: False, 0.3)
    assert app.starting and gate.launched == []
    gate.release(0)
    assert pump(app, lambda: len(gate.launched) == 1 and idle(app))
    pump(app, lambda: False, 0.3)
    assert len(gate.launched) == 1


def test_review_plan_then_start_launches_exactly_once(app, gate):
    app.review_plan()
    assert pump(app, lambda: len(gate.calls) == 1)
    app.start_run()
    app.start_run()                   #second click while starting: ignored
    assert pump(app, lambda: len(gate.calls) == 2)
    gate.release(1)
    assert pump(app, lambda: len(gate.launched) == 1)
    gate.release(0, {"round_id": "OLD", "task_count": 3, "problems": ["OLD REVIEW"]})
    assert pump(app, lambda: idle(app))
    pump(app, lambda: False, 0.3)
    assert len(gate.launched) == 1 and len(gate.calls) == 2
    assert "OLD REVIEW" not in pane(app), "an older review overwrote the newer plan"


def test_repeated_review_plan_clicks_show_only_the_newest_plan(app, gate):
    for _ in range(3):
        app.review_plan()
    assert pump(app, lambda: len(gate.calls) == 3)
    gate.release(2, {"round_id": "R", "task_count": 3, "problems": ["NEWEST"]})
    assert pump(app, lambda: "NEWEST" in pane(app))
    gate.release(0, {"round_id": "R", "task_count": 3, "problems": ["STALE SUCCESS"]})
    gate.release(1, exc=RuntimeError("STALE FAILURE"))
    pump(app, lambda: False, 0.5)
    assert "NEWEST" in pane(app) and "STALE" not in pane(app)
    assert gate.launched == [] and idle(app)


def test_stale_success_of_an_aborted_start_launches_nothing(app, gate):
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    app._start_aborted()              #as after an error in the window
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 2)
    gate.release(0)                   #success of the first, aborted start
    pump(app, lambda: False, 0.4)
    assert gate.launched == [] and app.starting
    gate.release(1)
    assert pump(app, lambda: len(gate.launched) == 1 and idle(app))


def test_stale_failures_neither_abort_the_current_start_nor_overwrite_its_plan(app, gate):
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    app._start_aborted()
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 2)
    gate.release(0, exc=RuntimeError("first start's plan failed late"))
    pump(app, lambda: False, 0.4)
    assert app.starting and str(app.btn_start.cget("state")) == "disabled", "a stale failure aborted the current start"
    assert "late" not in pane(app)
    gate.release(1)
    assert pump(app, lambda: len(gate.launched) == 1 and idle(app))
    #an older review failing after a newer plan leaves the newer plan shown
    app.review_plan()
    app.review_plan()
    assert pump(app, lambda: len(gate.calls) == 4)
    gate.release(3)
    assert pump(app, lambda: "Ready" in pane(app))
    shown = pane(app)
    gate.release(2, exc=RuntimeError("old review failed"))
    pump(app, lambda: False, 0.4)
    assert pane(app) == shown and len(gate.launched) == 1


def test_an_exception_while_preparing_the_plan_restores_the_window(app, gate):
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    gate.release(0, exc=RuntimeError("plan exploded"))
    assert pump(app, lambda: idle(app))
    assert "failed: RuntimeError: plan exploded" in pane(app) and "computing" not in pane(app)


def test_an_exception_after_the_plan_restores_the_window_and_the_queue_keeps_running(app, gate, monkeypatch):
    def broken(cfg, p):
        raise RuntimeError("launch exploded")
    monkeypatch.setattr(app, "_launch", broken)
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    gate.release(0)
    assert pump(app, lambda: idle(app)), "a failing callback left the start pending"
    assert any("launch exploded" in str(m) for _, m, *_ in app.shown)
    later = []
    app._work("Later", lambda: 7, later.append)
    assert pump(app, lambda: later == [7], 5), "the window stopped processing its queue"


def test_missing_server_packages_restore_the_window_and_a_new_start_works(app, gate, monkeypatch):
    remote = StubRemote(fail="REMOTE_DEPENDENCIES_MISSING: sentence_transformers, torch")
    use_remote(app, monkeypatch, remote)
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    gate.release(0)
    assert pump(app, lambda: remote.starts == 1 and idle(app))
    title, msg = app.shown[-1][:2]
    assert title == "Remote Run" and "Install Dependencies" in msg and "Nothing was submitted" in msg
    assert app.remote_job is None and app.m_run.cget("text").startswith("Not submitted: ")
    #confirmed before submission: the next start is allowed and submits once
    remote.fail = None
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 2)
    gate.release(1)
    assert pump(app, lambda: (app.remote_job or {}).get("state") == "COMPLETED" and idle(app))
    assert remote.starts == 2


def test_an_unconfirmed_remote_start_keeps_blocking_a_new_start(app, gate, monkeypatch):
    remote = StubRemote(uncertain=True)
    use_remote(app, monkeypatch, remote)
    app.start_run()
    assert pump(app, lambda: len(gate.calls) == 1)
    gate.release(0)
    assert pump(app, lambda: remote.starts == 1 and not app.running and not app.starting)
    assert app.remote_job["state"] == "UNKNOWN" and "never resubmitted" in app.m_run.cget("text")
    app.start_run()
    pump(app, lambda: False, 0.3)
    assert remote.starts == 1 and len(gate.calls) == 1, "an unresolved submission was sent again"
    assert app.shown[-1][0] == "Remote run" and "never sent twice" in app.shown[-1][1]
    app.remote_job = None


def test_duplicate_clicks_launch_once_and_the_window_stays_responsive(app, gate):
    ticks = []
    app.schedule(150, lambda: ticks.append(app.starting))
    for _ in range(3):
        app.start_run()
        app.review_plan()
    assert pump(app, lambda: len(gate.calls) == 4)
    assert "Run: Submitting" in app.nav_status.cget("text")
    assert pump(app, lambda: ticks == [True], 5), "the timer did not fire while plans were computing"
    for i in (3, 2, 1, 0):
        gate.release(i)
    assert pump(app, lambda: len(gate.launched) == 1 and idle(app))
    pump(app, lambda: False, 0.4)
    assert len(gate.launched) == 1


def test_failed_checks_never_stay_in_progress(app, gate, monkeypatch):
    import jevbah_public.datasets as D

    def broken(*a, **k):
        raise OSError("disk unavailable")
    monkeypatch.setattr(D, "check_skillret", broken)
    monkeypatch.setattr(D, "check_model", broken)
    app.verify_skillret()
    app.verify_model()
    status = lambda: app.data_status.get("1.0", "end")       # noqa: E731
    assert pump(app, lambda: status().count("not verified: OSError: disk unavailable") == 2)
    assert "hashing files" not in status()
