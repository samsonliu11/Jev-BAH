import os
import time

import pytest

tk = pytest.importorskip("tkinter")


@pytest.fixture(scope="module")
def app(tmp_path_factory, tk_root):
    tmp = tmp_path_factory.mktemp("gui")
    mp = pytest.MonkeyPatch()
    mp.setenv("JEVBAH_HOME", str(tmp / "home"))
    mp.setenv("JEVBAH_OUTPUT", str(tmp / "runs"))
    root = tk_root
    from tkinter import messagebox
    mp.setattr(messagebox, "showerror", lambda *a, **k: None)
    mp.setattr(messagebox, "showinfo", lambda *a, **k: None)
    mp.setattr(messagebox, "askyesno", lambda *a, **k: False)
    from jevbah_public.gui.app import App
    a = App(root)
    a.tmp = tmp
    yield a
    a.dispose()
    mp.undo()


def pump(app, cond, seconds=60):
    t = time.time()
    while time.time() - t < seconds and not cond():
        app.root.update()
        time.sleep(0.02)
    return cond()


def test_all_pages_render(app):
    for name in app.PAGES:
        app.show(name)
        app.root.update()
        assert app.current == name


def test_key_field_hidden_and_memory_only(app):
    assert app.key_entry.cget("show") == "•"
    app.v_key.set("gui-test-dummy-key-0123456789")
    app.use_key()
    assert app.v_key.get() == "" and app.secrets.is_set
    assert "gui-test-dummy-key" not in app.key_status.cget("text")
    settings = (app.tmp / "home" / "settings.json")
    assert not settings.exists() or "gui-test-dummy-key" not in settings.read_text()
    app.clear_key()
    assert not app.secrets.is_set


def test_replay_fixture_in_monitor(app):
    app.replay_fixture()
    t = app.monitor.phase_totals()
    assert app.monitor.status == "LIVE_COMPLETED" and (t["phase_a_jev_calls"], t["phase_b_calls"]) == (653, 347)
    assert "1000/1000" in app.bars["a"][1].cget("text") and "347/347" in app.bars["b"][1].cget("text")


def test_fake_run_through_gui(app):
    app.v_mode.set("CUSTOM")
    app.v_custom_n.set("15")
    app.v_provider.set("FAKE")
    app.v_source.set("SYNTHETIC")
    app.start_run()
    assert pump(app, lambda: app.run_summary is not None, 120)
    assert app.run_summary["status"] == "TESTED_WITH_FAKE_PROVIDER"
    assert app.monitor.status == "TESTED_WITH_FAKE_PROVIDER"
    assert "SYNTHETIC" in app.banner.cget("text")


def test_live_without_key_or_data_is_blocked(app):
    app.v_mode.set("PAPER_REPRODUCTION")
    app.v_provider.set("LIVE")
    app.start_run()
    pump(app, lambda: "Blocked" in app.plan_text.get("1.0", "end"), 30)
    assert "Blocked" in app.plan_text.get("1.0", "end") and not app.running


def test_theme_switch(app):
    app.apply_theme("dark")
    app.root.update()
    assert app.theme == "dark"
    app.apply_theme("light")


def test_environment_check_from_gui(app):
    app.check_environment()
    assert pump(app, lambda: app.env_report is not None, 120)
    assert app.env_report["independence"]["research_server_required"] == "No"


def test_status_lists_use_a_fixed_pitch_font(app):
    from tkinter import font as tkfont
    for widget in (app.home_env, app.plan_text, app.data_status, app.m_stats):
        assert tkfont.Font(font=widget.cget("font")).metrics("fixed") == 1


def test_paths_in_results_and_ledger_are_shown_relative_to_home(app, monkeypatch):
    from pathlib import Path
    from jevbah_public.gui.app import tilde
    run_dir = Path.home() / "Jev-BAH-Public-Runs" / "some-run"
    assert tilde(run_dir).startswith("~")
    app.fill_results_from_run({"run_id": "r", "status": "TESTED_WITH_FAKE_PROVIDER", "evidence_class": "SYNTHETIC", "run_dir": str(run_dir)})
    shown = [app.tree.item(i)["values"] for i in app.tree.get_children()]
    row = next(v for v in shown if v[0] == "run_dir")
    assert str(row[1]).startswith("~") and str(Path.home()) not in str(row[1])
    app.show_ledger()
    assert "None" not in app.budget_text.get("1.0", "end")


def test_dataset_page_keeps_both_results(app):
    app._set_data("skillret", [("ok", "SkillRet (test)", "all files verified")])
    app._set_data("model", [("warn", "Dense model", "needs import")])
    text = app.data_status.get("1.0", "end")
    assert "SkillRet (test)" in text and "Dense model" in text


def test_display_value_keeps_exact_short_decimals():
    from jevbah_public.gui.app import display_value
    assert display_value(0.107390556) == "0.107390556"          #usd stays exact
    assert display_value(-0.004912087912087912) == "-0.00491209"
    assert display_value([0.3181329587536671, 0.37703802934291275]) == "[0.318133, 0.377038]"
    assert display_value({"both": 562, "rag_only": 47}) == "both 562; rag_only 47"
    assert display_value(None) == "None" and display_value(True) == "True"


def test_dark_theme_button_text_stays_readable(app):
    from jevbah_public.gui.app import THEMES
    app.apply_theme("dark")
    app.root.update()
    buttons, stack = [], [app.root]
    while stack:
        w = stack.pop()
        if w.winfo_class() == "Button":
            buttons.append(w)
        stack.extend(w.winfo_children())
    expected = THEMES["light"]["fg"] if app.aqua else THEMES["dark"]["fg"]
    assert buttons and all(b.cget("fg") == expected for b in buttons)
    app.apply_theme("light")


def test_error_and_export_messages_hide_the_home_folder(app, monkeypatch):
    from pathlib import Path
    from tkinter import messagebox
    from jevbah_public.gui.app import tilde_text
    shown = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **k: shown.append(text))
    monkeypatch.setattr(messagebox, "showinfo", lambda title, text, **k: shown.append(text))
    secret = Path.home() / "private-folder" / "file.json"
    assert tilde_text(f"FileNotFoundError: {secret}").endswith("~" + os.sep + os.path.join("private-folder", "file.json"))

    def boom():
        raise FileNotFoundError(str(secret))
    app._work("Test", boom, lambda r: None)
    assert pump(app, lambda: bool(shown), 30)
    app.offline_result = {"rounds": {}}
    old_output = app.v_output.get()
    app.v_output.set(str(Path.home() / "not-created-by-this-test"))   #export_tables is stubbed
    monkeypatch.setattr("jevbah_public.figures.export_tables", lambda result, folder: {"a.csv": str(folder)})
    app.export_tables()
    assert pump(app, lambda: len(shown) >= 2, 30)
    app.offline_result = None
    app.v_output.set(old_output)
    assert "~" in shown[-1]
    assert shown and all(str(Path.home()) not in text for text in shown), shown
