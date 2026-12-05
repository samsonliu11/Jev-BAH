import json
import time
from pathlib import Path

import pytest

from jevbah_public import settings as app_settings
from jevbah_public.secrets_store import (ENV_FILE_LIMIT, REDACTOR, SecretStore, credential_store_name, read_env_value)

KEY = "unit-test-dummy-key-env-0123456789abcd"     #dummy key
KEY2 = "unit-test-dummy-key-second-9876543210zz"   #dummy key
OTHER = "unrelated-dummy-secret-value-000111222"   #must never be read


def _env(tmp_path, text, name=".env"):
    p = tmp_path / name
    p.write_bytes(text if isinstance(text, bytes) else text.encode())
    return p


def test_env_file_reads_only_the_named_literal_value(tmp_path):
    p = _env(tmp_path, f"# comment\nOTHER_TOKEN={OTHER}\nexport TYPESAFE_API_KEY='{KEY}'\nX=1\n")
    assert read_env_value(p, "TYPESAFE_API_KEY") == KEY
    assert OTHER not in REDACTOR.values(), "unrelated values are never registered or kept"
    p = _env(tmp_path, f'MY_KEY="{KEY}"\n')
    assert read_env_value(p, "MY_KEY") == KEY
    p = _env(tmp_path, f"MY_KEY={KEY}  # trailing comment\n")
    assert read_env_value(p, "MY_KEY") == KEY
    p = _env(tmp_path, f"MY_KEY={KEY2}\nMY_KEY={KEY}\n")
    assert read_env_value(p, "MY_KEY") == KEY, "the last assignment wins, like a shell"


@pytest.mark.parametrize("text,code", [
    ("OTHER=1\n", "ENV_KEY_NOT_FOUND"),
    ("TYPESAFE_API_KEY=\n", "ENV_KEY_NOT_FOUND"),
    ("TYPESAFE_API_KEY=$(touch PWNED)\n", "ENV_VALUE_NOT_LITERAL"),
    ("TYPESAFE_API_KEY=`touch PWNED`\n", "ENV_VALUE_NOT_LITERAL"),
    ("TYPESAFE_API_KEY=${HOME}abcdefghijklmnop\n", "ENV_VALUE_NOT_LITERAL"),
    ("TYPESAFE_API_KEY=has a space inside it\n", "API_KEY_FORMAT_INVALID"),
])
def test_env_file_rejects_bad_values_and_never_executes(tmp_path, text, code, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _env(tmp_path, text)
    with pytest.raises(ValueError, match=code):
        read_env_value(p, "TYPESAFE_API_KEY")
    assert not (tmp_path / "PWNED").exists()


def test_env_file_limits(tmp_path):
    with pytest.raises(ValueError, match="ENV_FILE_NOT_FOUND"):
        read_env_value(tmp_path / "missing.env")
    with pytest.raises(ValueError, match="ENV_FILE_TOO_LARGE"):
        read_env_value(_env(tmp_path, "A=" + "x" * ENV_FILE_LIMIT))
    with pytest.raises(ValueError, match="ENV_FILE_NOT_UTF8"):
        read_env_value(_env(tmp_path, b"TYPESAFE_API_KEY=\xff\xfe\xfd\n"))
    for bad in ("", "1ABC", "A-B", "A B", "A;rm"):
        with pytest.raises(ValueError, match="ENV_VAR_NAME_INVALID"):
            read_env_value(_env(tmp_path, "A=1\n"), bad)
        with pytest.raises(ValueError, match="ENV_VAR_NAME_INVALID"):
            SecretStore().load_environment(bad, environ={})


def test_source_labels():
    s = SecretStore()
    assert s.source_label == "None"
    s.set(KEY)
    assert s.source_label == "Typed (this session)"
    s.load_environment("MY_KEY_VAR", environ={"MY_KEY_VAR": KEY2})
    assert s.source_label == "Environment variable MY_KEY_VAR" and s.reveal_for_client() == KEY2
    s.set(KEY, "keyring")
    assert s.source_label == credential_store_name()
    assert credential_store_name() in ("System Keychain", "Windows Credential Manager", "Secret Service")


def test_settings_never_keep_a_secret(tmp_path):
    s = SecretStore()
    s.set(KEY)
    env = {"JEVBAH_HOME": str(tmp_path)}
    app_settings.save({"output_dir": "~/runs", "server": {"hostname": "example.org", "username": KEY, "password": "x"},
                       "budget": {"max_usd": "1"}, "api_key": KEY, "credential_store_saved": True}, environ=env)
    raw = (tmp_path / "settings.json").read_text()
    assert KEY not in raw and "password" not in raw and "api_key" not in raw
    loaded = app_settings.load(environ=env)
    assert loaded["server"] == {"hostname": "example.org"} and loaded["credential_store_saved"] is True
    assert oct((tmp_path / "settings.json").stat().st_mode & 0o777) == "0o600"


#gui flows with an in-memory credential store, never the real keychain
tk = pytest.importorskip("tkinter")


class MemoryKeyring:
    def __init__(self, fail=False):
        self.data, self.reads, self.fail = {}, 0, fail

    def backend(self):
        import keyring.backend
        from keyring.backends import fail
        if self.fail:
            return fail.Keyring()
        mem = self

        class Backend(keyring.backend.KeyringBackend):
            priority = 1

            def get_password(self, service, user):
                mem.reads += 1
                return mem.data.get((service, user))

            def set_password(self, service, user, value):
                mem.data[(service, user)] = value

            def delete_password(self, service, user):
                mem.data.pop((service, user), None)
        return Backend()


@pytest.fixture(scope="module")
def gui(tmp_path_factory, tk_root):
    """One shared window (tk cannot reopen a root reliably on macOS); the keychain is never used."""
    keyring = pytest.importorskip("keyring")
    previous = keyring.get_keyring()
    tmp = tmp_path_factory.mktemp("cred")
    mp = pytest.MonkeyPatch()
    mp.setenv("JEVBAH_HOME", str(tmp / "home"))
    mp.setenv("JEVBAH_OUTPUT", str(tmp / "runs"))
    #a key in the environment and a .env nearby must not be picked up at startup
    mp.setenv("TYPESAFE_API_KEY", KEY2)
    (tmp / ".env").write_text(f"TYPESAFE_API_KEY={KEY2}\n")
    mp.chdir(tmp)
    checks = []
    from tkinter import messagebox
    mp.setattr(messagebox, "showerror", lambda *a, **k: checks.append(("error",) + a))
    mp.setattr(messagebox, "showinfo", lambda *a, **k: checks.append(("info",) + a))
    mp.setattr(messagebox, "askyesno", lambda *a, **k: True)
    from jevbah_public.gui import app as appmod

    def fake_check(*a, **k):
        checks.append(("tls",))
        return {"host": "api.example", "port": 443, "billed": False, "authentication": "Unverified", "ca_source": "test",
                "ok": True, "tls": "Connected", "error_type": None, "latency_ms": 1, "tls_version": "TLSv1.3", "detail": ""}
    mp.setattr(appmod, "free_connectivity_check", fake_check)
    mp.setattr(appmod, "read_env_value", lambda *a, **k: checks.append(("dotenv",) + a) or read_env_value(*a, **k))
    from jevbah_public import ensure_core_on_path
    ensure_core_on_path()
    from jev_bah.provider import typesafe_direct
    mp.setattr(typesafe_direct, "make_live_client", lambda *a, **k: (_ for _ in ()).throw(AssertionError("paid client")))
    startup = MemoryKeyring()
    from jevbah_public.secrets_store import KEYRING_SERVICE, KEYRING_USER
    startup.data[(KEYRING_SERVICE, KEYRING_USER)] = KEY
    keyring.set_keyring(startup.backend())
    root = tk_root
    a = appmod.App(root)
    a.checks, a.startup_store, a.home = checks, startup, tmp / "home"
    yield a
    a.dispose()
    mp.undo()
    keyring.set_keyring(previous)


@pytest.fixture
def make_app(gui):
    import keyring

    def make(store: MemoryKeyring, saved: bool):
        gui.secrets.clear()
        gui.clear_key()
        gui.checks.clear()
        gui.settings["credential_store_saved"] = saved
        app_settings.save(gui.settings)
        keyring.set_keyring(store.backend())
        return gui
    return make


def pump(app, cond, seconds=10):
    t = time.time()
    while time.time() - t < seconds and not cond():
        app.root.update()
        time.sleep(0.02)
    return cond()


def _tree_has(root: Path, value: str) -> list[str]:
    hits = []
    for p in root.rglob("*"):
        if p.is_file() and value.encode() in p.read_bytes():
            hits.append(str(p))
    return hits


def test_nothing_is_restored_or_scanned_at_startup_without_a_saved_key(gui):
    pump(gui, lambda: False, seconds=1)
    assert not gui.secrets.is_set and gui.startup_store.reads == 0
    assert gui.key_status.cget("text") == "API Key: Not configured"
    assert not [c for c in gui.checks if c[0] in ("tls", "dotenv")], "no .env read and no check without a key"


def test_saved_key_is_restored_with_automatic_tls_check(make_app):
    from jevbah_public.secrets_store import KEYRING_SERVICE, KEYRING_USER
    store = MemoryKeyring()
    store.data[(KEYRING_SERVICE, KEYRING_USER)] = KEY
    a = make_app(store, saved=False)
    a.restore_credential()
    pump(a, lambda: False, seconds=0.5)
    assert not a.secrets.is_set and store.reads == 0, "never read unless the user saved a key before"
    a.settings["credential_store_saved"] = True
    a.restore_credential()   #the same call the window schedules at startup
    assert pump(a, lambda: a.secrets.is_set and ("tls",) in a.checks)
    assert pump(a, lambda: "Unverified" in a.conn_status.cget("text"))
    assert a.secrets.source == "keyring" and a.secrets.reveal_for_client() == KEY
    assert a.key_status.cget("text") == f"API Key: Configured   Credential Source: {credential_store_name()}"
    text = a.conn_status.cget("text")
    assert "TLS Connection: Connected" in text and "API Credential: Configured" in text
    assert "API Authentication: Unverified" in text and "nothing was billed" in text
    assert "Authentication: Verified" not in text and "Authenticated" not in text
    assert not [c for c in a.checks if c[0] in ("error", "info")], "restore shows no dialog"


def test_env_import_for_this_session(make_app, monkeypatch, tmp_path):
    from tkinter import filedialog
    p = _env(tmp_path, f"OTHER_TOKEN={OTHER}\nTYPESAFE_API_KEY={KEY}\n")
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **k: str(p))
    store = MemoryKeyring()
    a = make_app(store, saved=False)
    monkeypatch.setattr(a, "ask_storage", lambda: "session")
    a.import_env_file()
    assert a.secrets.reveal_for_client() == KEY and a.secrets.source == "dotenv"
    assert "Credential Source: .env import (this session)" in a.key_status.cget("text")
    assert store.data == {} and not app_settings.load().get("credential_store_saved")
    assert pump(a, lambda: ("tls",) in a.checks)
    home = a.home
    a.persist()
    assert not _tree_has(home, KEY) and not _tree_has(home, OTHER)
    assert p.read_text() == f"OTHER_TOKEN={OTHER}\nTYPESAFE_API_KEY={KEY}\n", "the .env file is left untouched"


def test_env_import_saved_to_store_and_cancel(make_app, monkeypatch, tmp_path):
    from tkinter import filedialog
    from jevbah_public.secrets_store import KEYRING_SERVICE, KEYRING_USER
    p = _env(tmp_path, f"TYPESAFE_API_KEY={KEY}\n")
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **k: str(p))
    store = MemoryKeyring()
    a = make_app(store, saved=False)
    monkeypatch.setattr(a, "ask_storage", lambda: None)
    a.import_env_file()
    assert not a.secrets.is_set, "cancel keeps nothing"
    monkeypatch.setattr(a, "ask_storage", lambda: "store")
    a.import_env_file()
    assert store.data[(KEYRING_SERVICE, KEYRING_USER)] == KEY and a.secrets.source == "keyring"
    assert app_settings.load()["credential_store_saved"] is True
    a.keyring_delete()
    assert store.data == {} and app_settings.load()["credential_store_saved"] is False


def test_no_plaintext_fallback_without_a_credential_store(make_app):
    a = make_app(MemoryKeyring(fail=True), saved=False)
    a.v_key.set(KEY)
    a.use_key()
    assert a.secrets.is_set
    assert a._save_to_store(confirm=False) is False
    assert not app_settings.load().get("credential_store_saved")
    assert not _tree_has(a.home, KEY)


def test_replace_clear_and_invalid_keys(make_app):
    a = make_app(MemoryKeyring(), saved=False)
    a.v_key.set(KEY)
    a.use_key()
    a.v_key.set(KEY2)
    a.use_key()
    assert a.secrets.reveal_for_client() == KEY2 and a.v_key.get() == "", "the entry field is emptied"
    a.clear_key()
    assert not a.secrets.is_set and a.key_status.cget("text") == "API Key: Not configured"
    for bad in ("", "has space inside", "x" * 5000):
        a.v_key.set(bad)
        a.use_key()
        assert not a.secrets.is_set
    assert sum(1 for c in a.checks if c[0] == "error") == 3


def test_environment_variable_source_is_user_chosen(make_app, monkeypatch):
    monkeypatch.setenv("MY_TEAM_KEY", KEY)
    a = make_app(MemoryKeyring(), saved=False)
    assert not a.secrets.is_set
    a.load_env_key()
    assert a.secrets.reveal_for_client() == KEY2 and "Environment variable TYPESAFE_API_KEY" in a.key_status.cget("text")
    a.v_env_name.set("MY_TEAM_KEY")
    a.load_env_key()
    assert a.secrets.reveal_for_client() == KEY
    assert "Environment variable MY_TEAM_KEY" in a.key_status.cget("text")
    a.persist()
    assert json.loads((a.home / "settings.json").read_text())["env_var_name"] == "MY_TEAM_KEY"
    a.v_env_name.set("TYPESAFE_API_KEY")
