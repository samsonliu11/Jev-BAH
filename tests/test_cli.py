import json
import os
import subprocess
import sys

from jevbah_public import RELEASE_ROOT

FIXTURE = RELEASE_ROOT / "tests/fixtures/fresh1000_events_sanitized.jsonl.gz"


def run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "FORCE_COLOR", "CLICOLOR_FORCE")}
    e.update(env or {})
    return subprocess.run([sys.executable, str(RELEASE_ROOT / "run.py"), *args], capture_output=True, text=True, env=e, timeout=300,
                          cwd=str(RELEASE_ROOT))


def test_version():
    r = run("--version")
    assert r.returncode == 0 and "Jev-BAH 1.0.0rc5" in r.stdout


def test_check_environment_json():
    r = run("--check-environment", "--json", "--no-torch-probe")
    rep = json.loads(r.stdout)
    assert rep["independence"]["research_server_required"] == "No"
    assert rep["server_dependency_scan"]["findings"] == 0


def test_non_tty_output_has_no_ansi_even_with_auto_colour():
    r = run("--check-environment", "--no-torch-probe", env={"TERM": "xterm-256color", "COLORTERM": "truecolor"})
    assert "\x1b" not in r.stdout and "[ OK ]" in r.stdout


def test_no_color_env_and_flag():
    for args, env in ((("--no-color",), {"FORCE_COLOR": "1"}), ((), {"FORCE_COLOR": "1", "NO_COLOR": "1"})):
        r = run("--replay", str(FIXTURE), *args, env=env)
        assert "\x1b" not in r.stdout


def test_forced_colour_still_has_text_tags():
    r = run("--replay", str(FIXTURE), env={"FORCE_COLOR": "1", "TERM": "xterm-256color"})
    assert "\x1b[" in r.stdout and "[ OK ]" in r.stdout


def test_replay_fixture_shows_both_phases():
    r = run("--replay", str(FIXTURE), "--no-color")
    assert r.returncode == 0
    assert "LIVE_COMPLETED" in r.stdout and "1000/1000" in r.stdout and "347/347" in r.stdout and "Jev calls 653" in r.stdout
    assert "PROTOCOL_NOT_BOUND" not in r.stdout


def test_plain_log_file(tmp_path):
    log = tmp_path / "run.log"
    run("--replay", str(FIXTURE), "--log", str(log), env={"FORCE_COLOR": "1"})
    assert log.is_file() and "\x1b" not in log.read_text()


def test_fake_demo_custom(tmp_path):
    r = run("--fake-demo", "--tasks", "12", "--output", str(tmp_path), "--no-color")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "TESTED_WITH_FAKE_PROVIDER" in r.stdout and "SYNTHETIC" in r.stdout


def test_static_summary_lines_fit_a_narrow_terminal():
    from jevbah_public.terminal import display_width
    r = run("--replay", str(FIXTURE), env={"COLUMNS": "60"})
    assert r.returncode == 0
    assert all(display_width(line) <= 60 for line in r.stdout.splitlines()), max(r.stdout.splitlines(), key=display_width)
    assert "Elapsed — (replay)" in r.stdout
