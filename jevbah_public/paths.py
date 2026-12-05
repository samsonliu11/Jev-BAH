from __future__ import annotations

import os
import platform
import tempfile
from pathlib import Path

APP_DIR_NAME = "Jev-BAH-Public"


def user_data_dir(environ: dict | None = None) -> Path:
    env = os.environ if environ is None else environ
    if env.get("JEVBAH_HOME"):
        return Path(env["JEVBAH_HOME"]).expanduser()
    system = platform.system()
    home = Path.home()
    if system == "Darwin":
        return home / "Library" / "Application Support" / APP_DIR_NAME
    if system == "Windows":
        base = env.get("APPDATA") or str(home / "AppData" / "Roaming")
        return Path(base) / APP_DIR_NAME
    base = env.get("XDG_DATA_HOME") or str(home / ".local" / "share")
    return Path(base) / APP_DIR_NAME.lower()


def default_output_dir(environ: dict | None = None) -> Path:
    env = os.environ if environ is None else environ
    if env.get("JEVBAH_OUTPUT"):
        return Path(env["JEVBAH_OUTPUT"]).expanduser()
    return Path.home() / "Jev-BAH-Public-Runs"


def settings_path(environ: dict | None = None) -> Path:
    """Non-secret settings file."""
    return user_data_dir(environ) / "settings.json"


def is_within(path: str | Path, root: str | Path) -> bool:
    """True if the resolved path lies inside root."""
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def safe_child(root: str | Path, *parts: str) -> Path:
    """Join below root, refusing traversal."""
    for part in parts:
        if not part or Path(part).is_absolute() or ".." in Path(part).parts:
            raise ValueError("UNSAFE_PATH_COMPONENT")
    candidate = Path(root).joinpath(*parts)
    if not is_within(candidate, root):
        raise ValueError("PATH_ESCAPES_ROOT")
    return candidate


def writable_dir(path: str | Path) -> tuple[bool, str]:
    """Check that a directory is writable."""
    p = Path(path).expanduser()
    probe = None
    try:
        p.mkdir(parents=True, exist_ok=True)
        if not p.is_dir():
            return False, "NotADirectoryError: not a directory"
        #exclusive unique probe (o_creat | o_excl)
        fd, probe = tempfile.mkstemp(dir=p, prefix=".jevbah-probe-", suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(b"ok")
        return True, "writable"
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc.strerror or exc}"
    finally:
        if probe is not None:
            try:
                os.unlink(probe)
            except OSError:
                pass
