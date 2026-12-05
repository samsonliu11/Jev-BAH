from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import sqlite3
import sys
import tempfile
import threading
import traceback
from pathlib import Path

KEYRING_SERVICE = "jev-bah-public-research-edition"
KEYRING_USER = "typesafe-api-key"
DEFAULT_ENV_VAR = "TYPESAFE_API_KEY"

MIN_KEY_LENGTH = 16
MAX_KEY_LENGTH = 4096
#rfc 6750 bearer token syntax: the sdk sends the key as a bearer token
_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*")


def check_key(value) -> str:
    """Validated API key; errors name the rule, never the value."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("EMPTY_API_KEY")
    value = value.strip()
    if len(value) < MIN_KEY_LENGTH:
        raise ValueError(f"API_KEY_TOO_SHORT: at least {MIN_KEY_LENGTH} characters")
    if len(value) > MAX_KEY_LENGTH or not _TOKEN.fullmatch(value):
        raise ValueError("API_KEY_FORMAT_INVALID: letters, digits and - . _ ~ + / (= at the end) only")
    try:
        float(value)
    except ValueError:
        return value
    raise ValueError("API_KEY_FORMAT_INVALID: a number is not a key")

#credential patterns
_PATTERNS = [
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), True),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{16,}"), True),
    (re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|token|secret|password|passwd)[\"']?\s*[:=]\s*[\"']?)[^\s\"',;]{6,}"), True),
    (re.compile(r"\b(?:sk|ts|tsk|pk|rk)[-_][A-Za-z0-9_-]{16,}\b"), False),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), False),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), False),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), False),
]
REDACTED = "[REDACTED]"


class Redactor:
    def __init__(self):
        self._values: set[str] = set()
        self._lock = threading.Lock()

    def register(self, value: str) -> str:
        value = check_key(value)
        with self._lock:
            self._values.add(value)
        return value

    def values(self) -> list[str]:
        with self._lock:
            return sorted(self._values, key=len, reverse=True)

    def redact_registered(self, text) -> str:
        text = str(text)
        for value in self.values():
            text = text.replace(value, REDACTED)
        return text

    def redact(self, text) -> str:
        text = self.redact_registered(text)
        for pattern, keep in _PATTERNS:
            text = pattern.sub((lambda m: m.group(1) + REDACTED) if keep else REDACTED, text)
        return text


REDACTOR = Redactor()


def redact(text) -> str:
    return REDACTOR.redact(text)


def format_exception(exc: BaseException) -> str:
    """Traceback text with secrets removed."""
    return redact("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def _scrub_record(record: logging.LogRecord) -> None:
    try:
        record.msg = redact(record.getMessage())
    except Exception:
        record.msg = redact(record.msg)
    record.args = ()
    if record.exc_info and record.exc_info[1] is not None:
        record.exc_text = format_exception(record.exc_info[1])
        record.exc_info = None
    elif record.exc_text:
        record.exc_text = redact(record.exc_text)
    if record.stack_info:
        record.stack_info = redact(record.stack_info)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        _scrub_record(record)
        return True


def _install_record_factory() -> None:
    #redact every log record at creation
    base = logging.getLogRecordFactory()
    if getattr(base, "_jevbah_redacting", False):
        return

    def factory(*args, **kwargs):
        record = base(*args, **kwargs)
        _scrub_record(record)
        return record

    factory._jevbah_redacting = True
    logging.setLogRecordFactory(factory)


def redact_deep(value):
    """Copy of a JSON-like value with string values redacted; keys, numbers and literals unchanged."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_deep(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(redact_deep(v) for v in value)
    return value


def scrub_exception(exc: BaseException | None, _seen: set | None = None) -> None:
    """Remove secrets from an exception chain in place."""
    seen = _seen if _seen is not None else set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        try:
            exc.args = tuple(redact_deep(a) for a in exc.args)
        except Exception:
            pass
        for name, value in list(getattr(exc, "__dict__", {}).items()):
            if isinstance(value, (str, dict, list, tuple)):
                try:
                    setattr(exc, name, redact_deep(value))
                except Exception:
                    pass
        if exc.__cause__ is not None:
            scrub_exception(exc.__cause__, seen)
        exc = exc.__context__


class RedactingClient:
    """SDK client proxy that scrubs exceptions."""

    def __init__(self, client):
        self._client = client

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            try:
                return attr(*args, **kwargs)
            except BaseException as exc:
                scrub_exception(exc)
                raise
        return call


#persisted-output guard
QUARANTINE_DIR = "QUARANTINE_SECRET_FOUND"
#files with error-text fields that may be redacted in place
_EDITABLE_JSON = {"RESULT.json", "RECONCILIATION.json", "POSTPROCESS_ERROR.json", "PUBLIC_RUN_SUMMARY.json",
                  "offline_reproduction.json", "events.jsonl"}
_EDITABLE_CSV = {"reproduction_checks.csv"}
_EDITABLE_TEXT = {".txt", ".log"}
_ERROR_FIELDS = {"error", "postprocess_error", "problems", "differences", "first_difference", "detail", "message"}
#budget ledger: the only sqlite column with free error text
_SQLITE_ERROR_COLUMNS = {"program_requests": ("error",)}
_SQLITE_SIDECARS = ("-wal", "-journal", "-shm")
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.S)


def _needles(values: list[str]) -> list[bytes]:
    out = {v.encode() for v in values} | {v.replace("/", "\\/").encode() for v in values}
    return sorted(out, key=len, reverse=True)


def _has(text: str, values: list[str]) -> bool:
    return any(v in text for v in values)


def _redact_values(text: str, values: list[str]) -> str:
    for v in values:
        text = text.replace(v, REDACTED)
    return text


def _canonical(docs) -> str:
    return json.dumps(docs, sort_keys=True, allow_nan=True)


def _json_docs(text: str, jsonl: bool) -> list:
    return [json.loads(line) for line in text.splitlines() if line.strip()] if jsonl else [json.loads(text)]


def _json_hits(value, field, values, hits: list) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if _has(k, values):
                hits.append(None)
            _json_hits(v, k, values, hits)
    elif isinstance(value, list):
        for v in value:
            _json_hits(v, field, values, hits)
    elif isinstance(value, str) and _has(value, values):
        hits.append(field)


def _json_expected(value, values):
    if isinstance(value, dict):
        return {k: _json_expected(v, values) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_expected(v, values) for v in value]
    return _redact_values(value, values) if isinstance(value, str) else value


def _mask_json(path: Path, values: list[str], jsonl: bool) -> bool:
    text = path.read_bytes().decode("utf-8")
    docs = _json_docs(text, jsonl)
    hits: list = []
    for doc in docs:
        _json_hits(doc, None, values, hits)
    if not hits or any(h not in _ERROR_FIELDS for h in hits):
        return False

    #rewrite only the affected string tokens
    def fix(m):
        token = m.group(0)
        s = json.loads(token)
        return json.dumps(_redact_values(s, values), ensure_ascii=token.isascii()) if _has(s, values) else token
    new = _JSON_STRING.sub(fix, text)
    if _canonical(_json_docs(new, jsonl)) != _canonical([_json_expected(d, values) for d in docs]):
        return False
    _rewrite(path, new.encode("utf-8"))
    return True


def _mask_csv(path: Path, values: list[str]) -> bool:
    text = path.read_bytes().decode("utf-8")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows or any(_has(c, values) for c in rows[0]):
        return False
    header = rows[0]
    for row in rows[1:]:
        for i, cell in enumerate(row):
            if _has(cell, values) and (i >= len(header) or header[i] not in _ERROR_FIELDS):
                return False
    new_rows = [header] + [[_redact_values(c, values) for c in row] for row in rows[1:]]
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\r\n" if "\r\n" in text else "\n").writerows(new_rows)
    if list(csv.reader(io.StringIO(buf.getvalue(), newline=""))) != new_rows:
        return False
    _rewrite(path, buf.getvalue().encode("utf-8"))
    return True


def _mask_text(path: Path, values: list[str]) -> bool:
    _rewrite(path, _redact_values(path.read_bytes().decode("utf-8"), values).encode("utf-8"))
    return True


def _mask_file(path: Path, values: list[str]) -> bool:
    """Structured redaction of allowed error-text fields; False when the file cannot be edited safely."""
    try:
        if path.name in _EDITABLE_JSON:
            return _mask_json(path, values, jsonl=path.suffix == ".jsonl")
        if path.name in _EDITABLE_CSV:
            return _mask_csv(path, values)
        if path.suffix.lower() in _EDITABLE_TEXT:
            return _mask_text(path, values)
    except (ValueError, UnicodeDecodeError, csv.Error):
        return False
    return False


def _is_sqlite(path: Path) -> bool:
    with path.open("rb") as h:
        return h.read(16) == b"SQLite format 3\x00"


def _sidecar_of(path: Path) -> Path | None:
    for s in _SQLITE_SIDECARS:
        base = path.with_name(path.name[:-len(s)])
        if path.name.endswith(s) and base.is_file() and _is_sqlite(base):
            return base
    return None


def _contains(path: Path, needles: list[bytes]) -> bool:
    overlap = max(len(n) for n in needles)
    tail = b""
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            chunk = tail + block
            if any(n in chunk for n in needles):
                return True
            tail = chunk[-overlap:]
    return False


def _rewrite(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".jevbah-mask-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _mask_sqlite(path: Path, values: list[str]) -> str | None:
    """Redact allowed error columns through sqlite; returns the failure reason or None."""
    before = path.stat()
    con = sqlite3.connect(str(path))
    try:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        con.execute("PRAGMA secure_delete=ON")
        for table, columns in _SQLITE_ERROR_COLUMNS.items():
            if table not in tables:
                continue
            for col in columns:
                for v in values:
                    con.execute(f'update "{table}" set "{col}" = replace("{col}", ?, ?) '
                                f'where typeof("{col}") = \'text\' and instr("{col}", ?) > 0', (v, REDACTED, v))
        con.commit()
        if con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("VACUUM")
        intact = con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        con.close()
    after = path.stat()
    if (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino):
        return "SQLITE_FILE_REPLACED"
    return None if intact else "SQLITE_INTEGRITY_FAILED"


def _quarantine(path: Path, root: Path) -> None:
    dest = root / QUARANTINE_DIR / path.relative_to(root)
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(root / QUARANTINE_DIR, 0o700)
    os.chmod(path, 0o600)
    os.replace(path, dest)


def mask_persisted(paths) -> dict:
    """Redact registered keys in written files; failed lists every file that still holds one."""
    values = REDACTOR.values()
    entries: list[tuple[Path, Path]] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            entries += [(f, p) for f in sorted(p.rglob("*")) if f.is_file() and not f.is_symlink()
                        and QUARANTINE_DIR not in f.relative_to(p).parts]
        elif p.is_file():
            entries += [(f, p.parent) for f in [p] + [Path(str(p) + s) for s in _SQLITE_SIDECARS] if f.is_file()]
    report = {"files_checked": len(entries), "masked": [], "failed": []}
    if not values:
        return report
    needles = _needles(values)
    for f, root in entries:
        name = f.relative_to(root).as_posix()
        try:
            if _sidecar_of(f) is not None or not f.is_file():
                continue
            sqlite = _is_sqlite(f)
            group = [f] + ([Path(str(f) + s) for s in _SQLITE_SIDECARS if Path(str(f) + s).is_file()] if sqlite else [])
            if not any(_contains(g, needles) for g in group):
                continue
            #sqlite: controlled update only, never moved (budget ledger)
            if sqlite:
                reason = _mask_sqlite(f, values)
            else:
                reason = None if _mask_file(f, values) else "SECRET_IN_PROTECTED_FILE"
            if reason is None and any(g.is_file() and _contains(g, needles) for g in group):
                reason = "SECRET_STILL_PRESENT"
            if reason is None:
                report["masked"].append(f.name)
                continue
            if not sqlite and not f.name.endswith(".anchor.json"):
                _quarantine(f, root)
                reason += f" (moved to {QUARANTINE_DIR}/)"
            report["failed"].append(f"{name}: {reason}")
        except Exception as exc:
            report["failed"].append(f"{name}: {type(exc).__name__}")
    return report


def find_persisted(root) -> list[str]:
    """Files under root that hold a registered key; read only, nothing is changed or moved."""
    values = REDACTOR.values()
    root = Path(root)
    if not values or not root.is_dir():
        return []
    needles = _needles(values)
    return [f.relative_to(root).as_posix() for f in sorted(root.rglob("*"))
            if f.is_file() and not f.is_symlink() and _contains(f, needles)]


def redact_registered_deep(value):
    """Copy of a JSON-like value with secrets removed."""
    if isinstance(value, str):
        return REDACTOR.redact_registered(value)
    if isinstance(value, dict):
        return {k: redact_registered_deep(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(redact_registered_deep(v) for v in value)
    return value


def install_global_redaction() -> None:
    """Redact uncaught exceptions and log records."""
    def hook(exc_type, exc, tb):
        sys.stderr.write(redact("".join(traceback.format_exception(exc_type, exc, tb))))
    sys.excepthook = hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = lambda args: sys.stderr.write(
            redact("".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))))
    _install_record_factory()
    root = logging.getLogger()
    if not any(isinstance(f, RedactingFilter) for f in root.filters):
        root.addFilter(RedactingFilter())
    for handler in root.handlers:
        handler.addFilter(RedactingFilter())


class SecretStore:
    """In-memory API key holder."""

    def __init__(self):
        self._value: str | None = None
        self.source = "none"   #none | typed | environment | dotenv | keyring
        self.source_detail = ""
        self._lock = threading.Lock()

    def __repr__(self):
        return f"SecretStore(configured={self.is_set}, source={self.source!r})"

    __str__ = __repr__

    @property
    def is_set(self) -> bool:
        return bool(self._value)

    @property
    def source_label(self) -> str:
        return {"none": "None", "typed": "Typed (this session)", "dotenv": ".env import (this session)",
                "environment": f"Environment variable {self.source_detail}".strip(),
                "keyring": credential_store_name()}.get(self.source, self.source)

    def set(self, value: str, source: str = "typed", detail: str = "") -> None:
        value = (value or "").strip()
        if not value:
            raise ValueError("EMPTY_API_KEY")
        if any(ch.isspace() for ch in value) or len(value) > 4096:
            raise ValueError("API_KEY_FORMAT_INVALID")
        #keep every key registered for redaction
        REDACTOR.register(value)
        with self._lock:
            self._value = value
            self.source, self.source_detail = source, detail

    def reveal_for_client(self) -> str:
        """Key value for the SDK constructor only."""
        if not self._value:
            raise ValueError("API_CREDENTIAL_MISSING")
        return self._value

    def masked(self) -> str:
        return "not configured" if not self._value else f"configured ({len(self._value)} characters, hidden; source: {self.source})"

    def clear(self) -> None:
        #cleared keys stay redacted
        with self._lock:
            self._value = None
            self.source, self.source_detail = "none", ""

    #optional key sources
    def load_environment(self, name: str = DEFAULT_ENV_VAR, environ=None) -> bool:
        env = os.environ if environ is None else environ
        if not ENV_NAME.fullmatch(name or ""):
            raise ValueError("ENV_VAR_NAME_INVALID")
        value = env.get(name, "")
        if value:
            self.set(value, "environment", name)
            return True
        return False

    def import_env_file(self, path, name: str = DEFAULT_ENV_VAR) -> None:
        """Read one named key from a user-chosen .env file."""
        self.set(read_env_value(path, name), "dotenv")


ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
ENV_FILE_LIMIT = 64 * 1024


def read_env_value(path, name: str = DEFAULT_ENV_VAR) -> str:
    """Value of one variable in a .env file; the file is parsed as text, never executed or copied."""
    if not ENV_NAME.fullmatch(name or ""):
        raise ValueError("ENV_VAR_NAME_INVALID")
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError("ENV_FILE_NOT_FOUND")
    if p.stat().st_size > ENV_FILE_LIMIT:
        raise ValueError("ENV_FILE_TOO_LARGE")
    try:
        text = p.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("ENV_FILE_NOT_UTF8") from None
    found = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        if not sep or key.strip() != name:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        found = value
    if not found:
        raise ValueError(f"ENV_KEY_NOT_FOUND: {name}")
    if "$" in found or "`" in found:
        raise ValueError("ENV_VALUE_NOT_LITERAL")
    return check_key(found)


def credential_store_name() -> str:
    import platform
    return {"Darwin": "System Keychain", "Windows": "Windows Credential Manager"}.get(platform.system(), "Secret Service")


def keyring_available() -> bool:
    try:
        import keyring  # noqa: F401
        from keyring.backends import fail
        import keyring as kr
        return not isinstance(kr.get_keyring(), fail.Keyring)
    except Exception:
        return False


def keyring_save(store: SecretStore) -> None:
    """Save the key to the OS credential store."""
    import keyring
    keyring.set_password(KEYRING_SERVICE, KEYRING_USER, store.reveal_for_client())


def keyring_load(store: SecretStore) -> bool:
    import keyring
    value = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
    if value:
        store.set(value, "keyring")
        return True
    return False


def keyring_delete() -> None:
    import keyring
    try:
        keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)
    except Exception:
        pass
