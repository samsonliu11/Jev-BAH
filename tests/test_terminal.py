import io

import pytest

from jevbah_public.terminal import (Console, LivePanel, Style, TAGS, detect_mode, display_width, pad, strip_ansi, truncate)


class TTY(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


class Pipe(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return False


@pytest.mark.parametrize("env,expected", [
    ({"TERM": "xterm-256color"}, "256"), ({"COLORTERM": "truecolor", "TERM": "xterm"}, "truecolor"), ({"TERM": "xterm"}, "basic"),
    ({"TERM": "dumb"}, "none"), ({"NO_COLOR": "1", "TERM": "xterm-256color"}, "none"), ({"NO_COLOR": "", "TERM": "xterm-256color"}, "256"),
])
def test_detect_mode_tty(env, expected):
    assert detect_mode(TTY(), env) == expected


def test_no_color_flag_always_wins():
    assert detect_mode(TTY(), {"FORCE_COLOR": "1", "COLORTERM": "truecolor"}, no_color=True) == "none"
    assert detect_mode(TTY(), {"COLORTERM": "truecolor"}, requested="none") == "none"


def test_non_tty_is_plain_unless_forced():
    assert detect_mode(Pipe(), {"TERM": "xterm-256color", "COLORTERM": "truecolor"}) == "none"
    assert detect_mode(Pipe(), {"FORCE_COLOR": "1", "TERM": "xterm-256color"}) in ("256", "truecolor", "basic")
    assert detect_mode(Pipe(), {"FORCE_COLOR": "0"}) == "none"


@pytest.mark.parametrize("mode", ["truecolor", "256", "basic", "mono", "none"])
def test_status_is_never_colour_only(mode):
    s = Style(mode)
    for status, tag in TAGS.items():
        out = s.tag(status)
        assert strip_ansi(out) == tag
        if "\x1b[" in out:
            assert out.endswith("\x1b[0m")


def test_display_width_cjk_emoji_combining_ansi():
    assert display_width("abc") == 3
    assert display_width("预算") == 4
    assert display_width("é") == 1
    assert display_width("\x1b[31mred\x1b[0m") == 3
    assert display_width("🚀") == 2
    assert display_width("⚠️") == 2


@pytest.mark.parametrize("text", ["Jev-BAH 预算感知混合检索 🚀 status", "x" * 200, "\x1b[32m[ OK ]\x1b[0m 完成"])
@pytest.mark.parametrize("width", [1, 5, 10, 33, 80])
def test_truncate_never_exceeds_width(text, width):
    out = truncate(text, width)
    assert display_width(out) <= width
    assert "\x1b" not in out


def test_pad_uses_cells():
    assert display_width(pad("预算", 10)) == 10


def test_console_log_is_plain(tmp_path):
    stream = TTY()
    log = tmp_path / "log.txt"
    c = Console(stream, mode="truecolor", log_path=log)
    c.status("ok", "Label", "value")
    c.close()
    assert "\x1b[" in stream.getvalue()
    assert "\x1b" not in log.read_text()
    assert "[ OK ]" in log.read_text()


def test_pipe_output_has_no_ansi():
    stream = Pipe()
    c = Console(stream, environ={"TERM": "xterm-256color", "COLORTERM": "truecolor"})
    c.status("fail", "Something", "bad")
    c.heading("Heading")
    assert "\x1b" not in stream.getvalue()
    assert "[FAIL]" in stream.getvalue()


def test_live_panel_plain_mode_appends_lines():
    stream = Pipe()
    c = Console(stream, environ={})
    with LivePanel(c, plain_interval=10) as p:
        p.frame(["a", "b"], now=0.0)
        p.frame(["c"], now=1.0)   #throttled
        p.frame(["d"], now=20.0)
    out = stream.getvalue()
    assert "\x1b" not in out
    assert out.count("\n") == 2


def test_live_panel_dynamic_restores_screen_and_clips(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "get_terminal_size", lambda *a, **k: __import__("os").terminal_size((20, 5)))
    stream = TTY()
    c = Console(stream, environ={"TERM": "xterm-256color"})
    with LivePanel(c) as p:
        p.frame(["x" * 100, "预算" * 30, "line3", "line4", "line5", "line6"])
    out = stream.getvalue()
    assert out.startswith("\x1b[?1049h")
    assert out.endswith("\x1b[0m\x1b[?25h\x1b[?1049l")
    frame = out.split("\x1b[2J", 1)[1].split("\x1b[0m\x1b[?2026l")[0]
    lines = frame.split("\n")
    assert len(lines) <= 4
    assert all(display_width(line) <= 19 for line in lines)
