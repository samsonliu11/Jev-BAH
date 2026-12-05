from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import unicodedata

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
RESET = "\x1b[0m"
MODES = ("auto", "truecolor", "256", "basic", "mono", "none")

#role -> (truecolor rgb, 256-colour index, basic sgr code)
ROLES = {
    "ok": ((0, 150, 60), 28, "32"), "warn": ((190, 120, 0), 136, "33"), "fail": ((205, 45, 45), 160, "31"),
    "info": ((30, 120, 200), 32, "34"), "accent": ((140, 80, 200), 98, "35"), "muted": ((120, 120, 120), 244, "90"),
    "heading": ((30, 120, 200), 32, "34"), "run": ((0, 140, 160), 31, "36"),
}
TAGS = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]", "info": "[INFO]", "run": "[RUN ]", "muted": "[ -- ]",
        "skip": "[SKIP]", "unknown": "[ ?? ]"}


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def char_width(ch: str) -> int:
    cp = ord(ch)
    if cp == 0 or unicodedata.combining(ch) or cp in (0x200B, 0x200C, 0x200D, 0xFE0E, 0xFE0F):
        return 0
    if cp < 32 or 0x7F <= cp < 0xA0:
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    if 0x1F300 <= cp <= 0x1FAFF or 0x1F000 <= cp <= 0x1F2FF or 0x1F900 <= cp <= 0x1F9FF:
        return 2
    return 1


def display_width(text: str) -> int:
    """Terminal cells occupied by text."""
    plain = strip_ansi(text)
    width = 0
    prev = 0
    for ch in plain:
        if ch == "️" and prev == 1:
            width += 1
            prev = 2
            continue
        w = char_width(ch)
        width += w
        if w:
            prev = w
    return width


def truncate(text: str, width: int, ellipsis: str = "…") -> str:
    """Cut text to at most width cells."""
    plain = strip_ansi(text)
    if display_width(plain) <= width:
        return plain
    limit = max(0, width - display_width(ellipsis))
    out, used = [], 0
    for ch in plain:
        w = char_width(ch)
        if used + w > limit:
            break
        out.append(ch)
        used += w
    return "".join(out) + (ellipsis if width >= display_width(ellipsis) else "")


def pad(text: str, width: int) -> str:
    return text + " " * max(0, width - display_width(text))


def enable_windows_vt(stream) -> bool:
    """Enable ANSI on Windows consoles."""
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt
        handle = msvcrt.get_osfhandle(stream.fileno())
        kernel32 = ctypes.windll.kernel32
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def detect_mode(stream=None, environ: dict | None = None, requested: str = "auto", no_color: bool = False) -> str:
    env = os.environ if environ is None else environ
    stream = stream or sys.stdout
    if no_color or requested == "none":
        return "none"
    if env.get("NO_COLOR", "") != "":
        return "none"
    if requested in ("truecolor", "256", "basic", "mono"):
        return requested
    forced = env.get("FORCE_COLOR", "") not in ("", "0") or env.get("CLICOLOR_FORCE", "") not in ("", "0")
    tty = bool(getattr(stream, "isatty", lambda: False)())
    if not tty and not forced:
        return "none"
    if env.get("TERM", "") == "dumb" and not forced:
        return "none"
    if tty and not enable_windows_vt(stream):
        return "none"
    if env.get("COLORTERM", "").lower() in ("truecolor", "24bit"):
        return "truecolor"
    term = env.get("TERM", "")
    if "256" in term or os.name == "nt" or env.get("TERM_PROGRAM") in ("Apple_Terminal", "iTerm.app", "vscode", "WezTerm"):
        return "256"
    return "basic"


class Style:
    """Colour mode renderer."""

    def __init__(self, mode: str = "none", ascii_only: bool = False):
        if mode not in MODES or mode == "auto":
            raise ValueError("resolved colour mode required")
        self.mode = mode
        self.ascii_only = ascii_only

    def paint(self, text: str, role: str, bold: bool = False) -> str:
        if self.mode == "none":
            return text
        prefix = "\x1b[1m" if bold or self.mode == "mono" and role in ("fail", "warn", "heading") else ""
        if self.mode == "mono":
            return prefix + text + RESET if prefix else text
        rgb, idx, basic = ROLES.get(role, ROLES["muted"])
        code = {"truecolor": f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m", "256": f"\x1b[38;5;{idx}m", "basic": f"\x1b[{basic}m"}[self.mode]
        return prefix + code + text + RESET

    def tag(self, status: str) -> str:
        role = {"skip": "muted", "unknown": "warn"}.get(status, status)
        return self.paint(TAGS.get(status, TAGS["unknown"]), role, bold=True)

    def bar(self, fraction: float, width: int) -> str:
        width = max(4, width)
        fraction = min(1.0, max(0.0, fraction))
        filled = int(round(fraction * width))
        full, empty = ("#", ".") if self.ascii_only else ("█", "░")
        return full * filled + empty * (width - filled)


class Console:
    """Styled terminal output with an optional plain log."""

    def __init__(self, stream=None, *, mode: str = "auto", no_color: bool = False, log_path=None, environ=None, ascii_only=None):
        self.stream = stream or sys.stdout
        env = os.environ if environ is None else environ
        resolved = detect_mode(self.stream, env, mode, no_color)
        if ascii_only is None:
            encoding = (getattr(self.stream, "encoding", None) or "").lower()
            ascii_only = resolved == "none" and not encoding.startswith("utf") or env.get("JEVBAH_ASCII") == "1"
        self.style = Style(resolved, ascii_only=ascii_only)
        self._log = open(log_path, "a", encoding="utf-8") if log_path else None
        self._lock = threading.Lock()

    @property
    def tty(self) -> bool:
        return bool(getattr(self.stream, "isatty", lambda: False)())

    def columns(self) -> int:
        try:
            return max(20, shutil.get_terminal_size((100, 24)).columns)
        except (OSError, ValueError):
            return 100

    def write(self, text: str = "") -> None:
        with self._lock:
            try:
                self.stream.write(text + "\n")
                self.stream.flush()
            except UnicodeEncodeError:
                self.stream.write(strip_ansi(text).encode("ascii", "replace").decode("ascii") + "\n")
            if self._log:
                self._log.write(strip_ansi(text) + "\n")
                self._log.flush()

    def write_clipped(self, lines) -> None:
        """Write lines clipped to the terminal width."""
        width = self.columns() - 1
        for line in lines:
            self.write(line if display_width(line) <= width else truncate(line, width))

    def status(self, status: str, label: str, value: str = "") -> None:
        width = self.columns() - 1
        line = f"{self.style.tag(status)} {pad(label, 26)} {value}"
        self.write(line if display_width(line) <= width else self.style.tag(status) + " " + truncate(f"{pad(label, 26)} {value}", width - 7))

    def heading(self, title: str) -> None:
        self.write(self.style.paint(title, "heading", bold=True))

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None


class LivePanel:
    """In-place live panel."""

    def __init__(self, console: Console, *, plain_interval: float = 5.0):
        self.console = console
        self.dynamic = console.tty and console.style.mode != "none"
        self.plain_interval = plain_interval
        self._active = False
        self._last_plain = None

    def __enter__(self):
        if self.dynamic:
            self.console.stream.write("\x1b[?1049h\x1b[?25l")
            self.console.stream.flush()
            self._active = True
        return self

    def frame(self, lines: list[str], *, force: bool = False, now: float | None = None) -> None:
        import time
        now = time.monotonic() if now is None else now
        if self.dynamic:
            width = self.console.columns() - 1
            rows = shutil.get_terminal_size((100, 24)).lines
            clipped = []
            for line in lines[: max(1, rows - 1)]:
                clipped.append(line if display_width(line) <= width else truncate(line, width))
            out = "\x1b[?2026h\x1b[H\x1b[2J" + "\n".join(clipped) + "\x1b[0m\x1b[?2026l"
            self.console.stream.write(out)
            self.console.stream.flush()
        elif force or self._last_plain is None or now - self._last_plain >= self.plain_interval:
            self._last_plain = now
            self.console.write(" | ".join(strip_ansi(x).strip() for x in lines if strip_ansi(x).strip()))

    def __exit__(self, *exc):
        if self._active:
            self.console.stream.write(RESET + "\x1b[?25h\x1b[?1049l")
            self.console.stream.flush()
            self._active = False
        return False
