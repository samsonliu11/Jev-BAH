import json
import logging

import pytest

from jevbah_public.secrets_store import SecretStore, redact, format_exception, RedactingFilter, REDACTED

KEY = "unit-test-dummy-key-0123456789abcdef"   #dummy key


def test_store_never_reveals_in_repr():
    s = SecretStore()
    s.set(KEY)
    assert KEY not in repr(s) and KEY not in str(s) and KEY not in s.masked()
    assert s.reveal_for_client() == KEY
    s.clear()
    assert not s.is_set
    with pytest.raises(ValueError):
        s.reveal_for_client()


def test_registered_key_is_redacted_everywhere():
    s = SecretStore()
    s.set(KEY)
    assert KEY not in redact(f"error calling api with {KEY}")
    try:
        raise RuntimeError("bad key " + KEY)
    except RuntimeError as exc:
        assert KEY not in format_exception(exc)
    s.clear()
    assert KEY not in redact(KEY), "a cleared key stays redacted for the session"


def test_generic_credential_shapes_are_redacted():
    text = 'Authorization: Bearer abcdefghijklmnopqrstuvwxyz api_key="supersecretvalue" sk-ABCDEFGHIJKLMNOPQRSTUV'
    out = redact(text)
    assert "abcdefghijklmnopqrstuvwxyz" not in out and "supersecretvalue" not in out and "sk-ABCDEF" not in out
    assert out.count(REDACTED) == 3


def test_logging_filter_redacts(caplog):
    s = SecretStore()
    s.set(KEY)
    logger = logging.getLogger("jevbah-test")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO, logger="jevbah-test"):
        logger.info("key=%s", KEY)
    assert KEY not in caplog.text


def test_invalid_keys_rejected():
    s = SecretStore()
    for bad in ("", "   ", "has space inside", "x" * 5000):
        with pytest.raises(ValueError):
            s.set(bad)


def test_environment_source(monkeypatch):
    s = SecretStore()
    assert s.load_environment("JEVBAH_TEST_ENV_KEY", environ={"JEVBAH_TEST_ENV_KEY": KEY})
    assert s.source == "environment" and s.is_set


def test_gui_settings_never_store_a_key(tmp_path, monkeypatch):
    pytest.importorskip("tkinter")
    monkeypatch.setenv("JEVBAH_HOME", str(tmp_path))
    from jevbah_public.gui.app import save_settings, load_settings
    from jevbah_public.paths import settings_path
    save_settings({"output_dir": "~/x", "api_key": KEY, "theme": "dark", "token": KEY})
    raw = settings_path().read_text()
    assert KEY not in raw and set(json.loads(raw)) == {"output_dir", "theme"}
    assert "api_key" not in load_settings()
