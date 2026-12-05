import hashlib
import io
import json
import logging
import os
import sqlite3
import sys
import tempfile
import threading
import uuid
from pathlib import Path

import pytest

from jevbah_public import datasets as D
from jevbah_public import engine as E
from jevbah_public import secrets_store as S
from jevbah_public.paths import writable_dir

ROOT = Path(__file__).resolve().parents[1]


def dummy_key() -> str:
    return "dummy-not-a-real-key-" + uuid.uuid4().hex


def files_containing(root: Path, needle: str) -> list[str]:
    raw = needle.encode()
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and raw in p.read_bytes())


#writable-directory probe

def test_probe_leaves_legacy_probe_file_unchanged(tmp_path):
    legacy = tmp_path / ".jevbah-write-probe"
    legacy.write_text("user data")
    assert writable_dir(tmp_path)[0]
    assert legacy.read_text() == "user data"


def test_probe_never_writes_through_a_symlink(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    work = tmp_path / "work"
    work.mkdir()
    os.symlink(victim, work / ".jevbah-write-probe")
    assert writable_dir(work)[0]
    assert victim.read_text() == "precious" and (work / ".jevbah-write-probe").is_symlink()


def test_probe_skips_existing_names_symlink_or_file(tmp_path, monkeypatch):
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    work = tmp_path / "work"
    work.mkdir()
    os.symlink(victim, work / ".jevbah-probe-taken1.tmp")
    (work / ".jevbah-probe-taken2.tmp").write_text("ordinary")
    names = iter(["taken1", "taken2", "fresh0"])
    monkeypatch.setattr(tempfile, "_get_candidate_names", lambda: names)
    assert writable_dir(work)[0]
    assert victim.read_text() == "precious"
    assert (work / ".jevbah-probe-taken2.tmp").read_text() == "ordinary"
    assert not (work / ".jevbah-probe-fresh0.tmp").exists()


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="POSIX permissions as a normal user")
def test_probe_reports_read_only_directory(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        ok, why = writable_dir(ro)
        assert not ok and "PermissionError" in why
        assert list(ro.iterdir()) == []
    finally:
        ro.chmod(0o700)


def test_probe_concurrent_checks(tmp_path):
    results = []
    threads = [threading.Thread(target=lambda: results.append(writable_dir(tmp_path)[0])) for _ in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [True] * 24 and list(tmp_path.iterdir()) == []


def test_probe_cleans_up_after_write_failure(tmp_path, monkeypatch):
    import jevbah_public.paths as P

    def broken(fd, *a, **k):
        os.close(fd)
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(P.os, "fdopen", broken)
    ok, why = writable_dir(tmp_path)
    assert not ok and "No space left" in why
    assert list(tmp_path.iterdir()) == []


#historical key redaction

def test_replaced_and_cleared_keys_stay_redacted():
    store = S.SecretStore()
    a, b, c = dummy_key(), dummy_key(), dummy_key()
    store.set(a)
    store.set(b)
    assert a not in S.redact(f"old {a}") and b not in S.redact(f"new {b}")
    store.set(c)
    store.clear()
    for k in (a, b, c):
        assert k not in S.redact(f"value {k}")
    assert not store.is_set


def test_delayed_exception_from_an_earlier_request_is_redacted():
    store = S.SecretStore()
    first = dummy_key()
    store.set(first)
    try:
        raise RuntimeError(f"request failed for credential {first}")
    except RuntimeError as exc:
        late = exc
    store.set(dummy_key())
    assert first not in S.format_exception(late)


def test_concurrent_key_replacement_keeps_every_key_redacted():
    store = S.SecretStore()
    keys = [dummy_key() for _ in range(32)]
    threads = [threading.Thread(target=store.set, args=(k,)) for k in keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    text = S.redact(" ".join(keys))
    assert not any(k in text for k in keys) and store.is_set


class _SdkError(Exception):
    def __init__(self, message, status, body):
        super().__init__(message)
        self.message, self.status, self.body = message, status, body


def test_sdk_exception_chain_is_scrubbed_at_the_client_boundary():
    key = dummy_key()
    S.REDACTOR.register(key)

    class Client:
        def system_one(self, **kw):
            try:
                raise ConnectionError(f"socket closed while sending Authorization: Bearer {key}")
            except ConnectionError as low:
                raise _SdkError(f"401 for key {key}", 401, {"detail": [f"bad key {key}"]}) from low

    proxy = S.RedactingClient(Client())
    with pytest.raises(_SdkError) as info:
        proxy.system_one(state={})
    exc = info.value
    assert exc.status == 401 and isinstance(exc.__cause__, ConnectionError)
    chain = [exc, exc.__cause__]
    assert all(key not in str(e) and key not in repr(e.args) for e in chain)
    assert key not in json.dumps(exc.body) and key not in exc.message


def test_logging_handlers_added_later_are_redacted():
    key = dummy_key()
    S.REDACTOR.register(key)
    old_factory, old_hook, old_thook = logging.getLogRecordFactory(), sys.excepthook, threading.excepthook
    S.install_global_redaction()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
    log = logging.getLogger("sdk.transport.child")
    log.addHandler(handler)
    log.propagate = False
    try:
        log.warning("retrying with %s", key)
        try:
            raise ValueError(f"header {key}")
        except ValueError:
            log.exception("request failed")
    finally:
        log.removeHandler(handler)
        logging.setLogRecordFactory(old_factory)
        sys.excepthook, threading.excepthook = old_hook, old_thook
        root = logging.getLogger()
        for f in [f for f in root.filters if isinstance(f, S.RedactingFilter)]:
            root.removeFilter(f)
    out = stream.getvalue()
    assert "retrying with" in out and "request failed" in out and key not in out


#persisted records of a run

@pytest.fixture
def no_live_client(monkeypatch):
    import jev_bah.provider.typesafe_direct as td
    monkeypatch.setattr(td, "make_live_client", lambda *a, **k: (_ for _ in ()).throw(AssertionError("live client")))


def _fake_cfg(tmp_path, n=12):
    return E.RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=n, custom_label="guard",
                       output_dir=str(tmp_path))


def test_key_in_provider_error_never_persists(tmp_path, monkeypatch, no_live_client):
    import jevbah_public.fake_provider as fp
    key = dummy_key()
    S.SecretStore().set(key)
    real_enter = fp.FakeProviderSession.__enter__

    class Failing:
        def __init__(self, inner):
            self.inner, self.calls = inner, 0

        def __getattr__(self, name):
            attr = getattr(self.inner, name)
            if not callable(attr):
                return attr

            def call(*a, **k):
                self.calls += 1
                if self.calls == 3:
                    raise RuntimeError(f"transport error, credential {key} rejected")
                return attr(*a, **k)
            return call

    monkeypatch.setattr(fp.FakeProviderSession, "__enter__", lambda self: Failing(real_enter(self)))
    s = E.run(_fake_cfg(tmp_path))
    run_dir = tmp_path / s["run_id"]
    #frozen gateway records the exception type only
    assert s["status"] == "STOPPED_RECONCILIATION_REQUIRED" and "RuntimeError" in s["error"]
    assert s["secret_guard"] == {"files_checked": s["secret_guard"]["files_checked"], "masked": [], "failed": []}
    assert s["secret_guard"]["files_checked"] > 5 and files_containing(run_dir, key) == []
    for db in [p for p in run_dir.rglob("*") if p.is_file() and p.read_bytes()[:16] == b"SQLite format 3\x00"]:
        con = sqlite3.connect(db)
        assert con.execute("pragma integrity_check").fetchone()[0] == "ok"
        con.close()
    events = (run_dir / "events.jsonl").read_text()
    assert key not in events and key not in json.dumps(s)


def test_key_in_postprocess_error_never_persists(tmp_path, monkeypatch, no_live_client):
    import jev_bah.calibrated.confirmatory as conf
    key = dummy_key()
    S.SecretStore().set(key)

    def boom(*a, **k):
        raise RuntimeError(f"analysis failed near {key}")
    monkeypatch.setattr(conf, "analyze", boom)
    s = E.run(_fake_cfg(tmp_path))
    run_dir = tmp_path / s["run_id"]
    assert (run_dir / "execution/POSTPROCESS_ERROR.json").is_file()
    assert "POSTPROCESS_ERROR.json" in s["secret_guard"]["masked"] and "RESULT.json" in s["secret_guard"]["masked"]
    assert files_containing(run_dir, key) == [] and key not in json.dumps(s)
    assert "[REDACTED]" in (run_dir / "execution/POSTPROCESS_ERROR.json").read_text()


@pytest.fixture
def fresh_redactor(monkeypatch):
    monkeypatch.setattr(S.REDACTOR, "_values", set())


def _ledger_with_row(folder: Path, **values):
    path, _ = E.create_local_ledger(folder, "LOCAL-FAKE")
    row = {"key": "req-" + uuid.uuid4().hex, "phase": "A", "run_binding": "rb-1", "local_key": "lk-1", "state": "charged_unknown",
           "physical": 1, "reserve_input": 567, "reserve_output": 0, "reserve_usd": "0.000023814", "input_tokens": None,
           "output_tokens": None, "usd": None, "error": None, "reserved_at": "2026-12-04T00:00:00+00:00", "settled_at": None}
    row.update(values)
    con = sqlite3.connect(path)
    con.execute(f"insert into program_requests ({','.join(row)}) values ({','.join('?' * len(row))})", tuple(row.values()))
    con.commit()
    con.close()
    return path, row


def _ledger_row(path: Path, row: dict) -> dict:
    con = sqlite3.connect(path)
    try:
        assert con.execute("pragma integrity_check").fetchone()[0] == "ok"
        return dict(zip(row, con.execute(f"select {','.join(row)} from program_requests").fetchone()))
    finally:
        con.close()


def test_guard_masks_the_ledger_error_column_and_keeps_the_ledger_intact(tmp_path, fresh_redactor):
    key = S.REDACTOR.register(dummy_key())
    path, row = _ledger_with_row(tmp_path / "ledger", error=f"RuntimeError: {key}")
    anchor = path.with_suffix(".sqlite.anchor.json")
    anchor_bytes, inode = anchor.read_bytes(), path.stat().st_ino
    report = S.mask_persisted([path])
    assert report["masked"] == ["programme.sqlite"] and not report["failed"]
    assert key.encode() not in path.read_bytes() and path.stat().st_ino == inode and anchor.read_bytes() == anchor_bytes
    assert _ledger_row(path, row) == {**row, "error": "RuntimeError: [REDACTED]"}


def test_key_outside_the_ledger_error_column_is_reported_and_never_rewritten(tmp_path, fresh_redactor):
    key = S.REDACTOR.register(dummy_key())
    path, row = _ledger_with_row(tmp_path / "ledger", local_key=key, error="RuntimeError")
    inode = path.stat().st_ino
    report = S.mask_persisted([path])
    assert report["masked"] == [] and report["failed"] == ["programme.sqlite: SECRET_STILL_PRESENT"]
    assert path.is_file() and path.stat().st_ino == inode and _ledger_row(path, row) == row


def test_exported_files_are_masked(tmp_path):
    from jevbah_public.figures import export_tables
    key = dummy_key()
    S.REDACTOR.register(key)
    result = {"rounds": {"X": {"evaluation": None, "checks": [{"check": "c", "status": "DIFFERENT",
                                                               "differences": [f"value {key}"]}]}}}
    written = export_tables(result, tmp_path / "exports")
    assert written and files_containing(tmp_path / "exports", key) == []


def test_key_is_never_written_to_settings_or_run_files(tmp_path, monkeypatch, no_live_client):
    key = dummy_key()
    store = S.SecretStore()
    store.set(key)
    s = E.run(_fake_cfg(tmp_path, 6), secrets=store)
    assert files_containing(tmp_path, key) == [] and s["secret_guard"]["masked"] == []
    home = Path(os.environ["JEVBAH_HOME"])
    if home.exists():
        assert files_containing(home, key) == []


#persisted redaction: structure and failure handling

def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path


def test_rejected_keys_never_reach_the_registry(fresh_redactor):
    store = S.SecretStore()
    bad = ["a", "abc", "true", "false", "null", "None", "0", "x" * 15, "1234567890123456", "1e100000000000000",
           "0.000285768000000", "has space inside the key", "tab\tinside-0123456789", "ключ-0123456789abcdef",
           'quote"0123456789abcdef', "back\\slash-0123456789", "=leading-0123456789abcdef", "x" * 5000]
    for value in bad:
        for setter in (store.set, S.REDACTOR.register):
            with pytest.raises(ValueError) as info:
                setter(value)
            assert len(value) < 4 or value not in str(info.value)
    assert S.REDACTOR.values() == [] and not store.is_set
    for good in ("abcdEFGH-1234_x~", "QUJDREVGR0hJSktMTU5PUA==", dummy_key()):
        store.set(good)
        assert good in S.REDACTOR.values()


def test_json_literals_numbers_and_field_names_survive_masking(tmp_path, fresh_redactor):
    key = S.REDACTOR.register("dummy-1234567890123456")
    text = ('{\n "reconciled": true,\n "verified_execution": false,\n'
            f' "error": "RuntimeError: Bearer {key} rejected",\n "problems": ["retry {key}"],\n'
            ' "physical_requests": 1234567890123456,\n "settled_usd": "0.000285768",\n "postprocess_error": null,\n'
            ' "run_id": "r-1"\n}\n')
    result = _write(tmp_path / "run" / "RESULT.json", text)
    plain = _write(tmp_path / "run" / "RECONCILIATION.json", '{"reconciled": true, "error": "none"}')
    report = S.mask_persisted([tmp_path / "run"])
    assert report["masked"] == ["RESULT.json"] and not report["failed"]
    assert plain.read_text() == '{"reconciled": true, "error": "none"}'
    new = result.read_text().splitlines()
    assert new[:3] == text.splitlines()[:3] and new[5:] == text.splitlines()[5:]
    doc = json.loads(result.read_text())
    assert doc["error"] == "RuntimeError: Bearer [REDACTED] rejected" and doc["problems"] == ["retry [REDACTED]"]
    assert doc["reconciled"] is True and doc["verified_execution"] is False and doc["postprocess_error"] is None
    assert doc["physical_requests"] == 1234567890123456 and doc["settled_usd"] == "0.000285768"


def test_json_escapes_and_escaped_slashes_are_masked(tmp_path, fresh_redactor):
    key = S.REDACTOR.register("dummy/key+value-0123456789==")
    f = _write(tmp_path / "POSTPROCESS_ERROR.json",
               '{"error": "line1\\n\\"Bearer dummy\\/key+value-0123456789==\\"\\t\\u00e9", "count": 3}')
    assert key.encode() not in f.read_bytes()
    report = S.mask_persisted([tmp_path])
    assert report["masked"] == ["POSTPROCESS_ERROR.json"] and not report["failed"]
    data = f.read_bytes()
    assert key.encode() not in data and key.replace("/", "\\/").encode() not in data
    assert json.loads(data) == {"error": 'line1\n"Bearer [REDACTED]"\té', "count": 3} and data.endswith(b', "count": 3}')


def test_key_equal_to_ordinary_json_content_is_quarantined_unchanged(tmp_path, fresh_redactor):
    S.REDACTOR.register("stage_a_physical_requests")
    run = tmp_path / "run"
    result = _write(run / "execution" / "RESULT.json", '{"stage_a_physical_requests": 6, "error": null}')
    records = _write(run / "execution" / "paired_records.json", '[{"task_id": "stage_a_physical_requests", "rag_correct": 1}]')
    originals = {p.name: p.read_bytes() for p in (result, records)}
    report = S.mask_persisted([run])
    moved = f"SECRET_IN_PROTECTED_FILE (moved to {S.QUARANTINE_DIR}/)"
    assert report["masked"] == [] and sorted(report["failed"]) == [
        f"execution/RESULT.json: {moved}", f"execution/paired_records.json: {moved}"]
    quarantine = run / S.QUARANTINE_DIR
    assert {p.name: p.read_bytes() for p in (quarantine / "execution").iterdir()} == originals
    assert not result.exists() and not records.exists() and quarantine.stat().st_mode & 0o777 == 0o700


def test_binary_files_are_never_edited_byte_by_byte(tmp_path, fresh_redactor):
    key = S.REDACTOR.register(dummy_key())
    run = tmp_path / "run"
    (run / "rag").mkdir(parents=True)
    dirty, clean = run / "rag" / "index.bin", run / "rag" / "vectors.npy"
    dirty.write_bytes(b"\x00\x93NUMPY" + os.urandom(64) + key.encode() + os.urandom(64))
    clean.write_bytes(b"\x93NUMPY" + os.urandom(256))
    snap = {p: p.read_bytes() for p in (dirty, clean)}
    report = S.mask_persisted([run])
    assert report["failed"] == [f"rag/index.bin: SECRET_IN_PROTECTED_FILE (moved to {S.QUARANTINE_DIR}/)"]
    assert (run / S.QUARANTINE_DIR / "rag" / "index.bin").read_bytes() == snap[dirty] and clean.read_bytes() == snap[clean]
    assert files_containing(run, key) == [f"{S.QUARANTINE_DIR}/rag/index.bin"]


def test_guard_leaves_sealed_records_and_frozen_data_byte_identical(tmp_path, no_live_client, fresh_redactor):
    s = E.run(_fake_cfg(tmp_path))
    run_dir = Path(s["run_dir"])
    key = S.REDACTOR.register(dummy_key())
    result = run_dir / "execution" / "RESULT.json"
    doc = {**json.loads(result.read_text()), "error": f"RuntimeError: {key}"}
    result.write_text(json.dumps(doc, sort_keys=True))

    def snapshot():
        return {p.relative_to(run_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in run_dir.rglob("*") if p.is_file() and p != result}
    before = snapshot()
    report = S.mask_persisted([run_dir])
    assert report["masked"] == ["RESULT.json"] and not report["failed"]
    assert snapshot() == before and json.loads(result.read_text()) == {**doc, "error": "RuntimeError: [REDACTED]"}
    frozen = json.loads((ROOT / "data/frozen_records/RECORDS_MANIFEST.json").read_text())
    for name, info in frozen["files"].items():
        assert hashlib.sha256((ROOT / "data/frozen_records" / name).read_bytes()).hexdigest() == info["sha256"]


def test_guard_failure_marks_the_run_failed(tmp_path, monkeypatch, no_live_client, fresh_redactor):
    import jev_bah.calibrated.confirmation as conf
    key = S.REDACTOR.register(dummy_key())
    monkeypatch.setattr(conf, "evaluate", lambda *a, **k: {"classification": f"note {key}"})
    s = E.run(_fake_cfg(tmp_path))
    run_dir = Path(s["run_dir"])
    assert s["status"] == "SECRET_GUARD_FAILED" and s["frozen_status"] == "TESTED_WITH_FAKE_PROVIDER"
    assert s["secret_guard"]["failed"] == [f"execution/evaluation.json: SECRET_IN_PROTECTED_FILE (moved to {S.QUARANTINE_DIR}/)"]
    assert files_containing(run_dir, key) == [f"{S.QUARANTINE_DIR}/execution/evaluation.json"]
    assert json.loads((run_dir / "PUBLIC_RUN_SUMMARY.json").read_text())["status"] == "SECRET_GUARD_FAILED"
    last = json.loads((run_dir / "events.jsonl").read_text().splitlines()[-1])
    assert last["event"] == "run_finished" and last["status"] == "SECRET_GUARD_FAILED"


def test_interrupted_run_still_checks_written_files(tmp_path, monkeypatch, no_live_client, fresh_redactor):
    import jev_bah.calibrated.confirmation as conf
    import jev_bah.calibrated.confirmatory as confirmatory
    key = S.REDACTOR.register(dummy_key())
    monkeypatch.setattr(conf, "evaluate", lambda *a, **k: {"classification": f"note {key}"})

    def interrupt(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(confirmatory, "analyze", interrupt)
    with pytest.raises(KeyboardInterrupt):
        E.run(_fake_cfg(tmp_path))
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert files_containing(run_dir, key) == [f"{S.QUARANTINE_DIR}/execution/evaluation.json"]


def test_export_reports_a_guard_failure(tmp_path, monkeypatch):
    import jevbah_public.figures as F
    monkeypatch.setattr(F, "mask_persisted", lambda paths: {"files_checked": 1, "masked": [], "failed": ["x.csv: SECRET"]})
    with pytest.raises(RuntimeError, match="SECRET_GUARD_FAILED"):
        F.export_tables({"rounds": {}}, tmp_path / "exports")


def test_replaced_and_cleared_keys_are_masked_in_files(tmp_path, fresh_redactor):
    store = S.SecretStore()
    a, b = dummy_key(), dummy_key()
    store.set(a)
    store.set(b)
    store.clear()
    err = _write(tmp_path / "execution" / "POSTPROCESS_ERROR.json",
                 json.dumps({"error": f"first {a} then {b}", "safe_resume": "Postprocessing only; never redispatch"}))
    events = _write(tmp_path / "events.jsonl", "".join(
        json.dumps({"seq": i, "event": "rag_progress", "detail": f"k {k}"}) + "\n" for i, k in enumerate((a, b), 1)))
    report = S.mask_persisted([tmp_path])
    assert sorted(report["masked"]) == ["POSTPROCESS_ERROR.json", "events.jsonl"] and not report["failed"]
    assert files_containing(tmp_path, a) == files_containing(tmp_path, b) == []
    assert [json.loads(line)["seq"] for line in events.read_text().splitlines()] == [1, 2]
    assert json.loads(err.read_text())["error"] == "first [REDACTED] then [REDACTED]"


def test_event_log_redacts_values_and_keeps_json_types(tmp_path, fresh_redactor):
    key = S.REDACTOR.register(dummy_key())
    stream = E.EventStream("r", log_path=tmp_path / "events.jsonl")
    stream.note({"event": "x", "token": 1234567, "detail": f"token=abcdef123456 and {key}", "ok": True})
    stream.close()
    doc = json.loads((tmp_path / "events.jsonl").read_text())
    assert doc["token"] == 1234567 and doc["ok"] is True
    assert key not in doc["detail"] and "abcdef123456" not in doc["detail"]


#model installation

@pytest.fixture
def small_model(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    files = {"config.json": b'{"x": 1}', "sub/weights.bin": os.urandom(2048)}
    for name, data in files.items():
        (src / name).write_bytes(data)
    manifest = tmp_path / "minilm_manifest.json"
    manifest.write_text(json.dumps({"files": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}}))
    monkeypatch.setattr(D, "MODEL_MANIFEST", manifest)
    return src, files


def _installed(target: Path) -> dict:
    return {str(p.relative_to(target)): p.read_bytes() for p in sorted(target.rglob("*")) if p.is_file()}


def _leftovers(parent: Path) -> list[str]:
    return [p.name for p in parent.iterdir() if p.name.startswith((".minilm-staging-", ".minilm-previous-"))]


def test_model_install_and_replace(tmp_path, small_model):
    src, files = small_model
    target = tmp_path / "data" / "models" / "minilm"
    D.import_model(src, confirmed=True, dest=target)
    assert _installed(target)["sub/weights.bin"] == files["sub/weights.bin"] and (target / "manifest.json").is_file()
    (target / "stale.txt").write_text("old")
    D.import_model(src, confirmed=True, dest=target)
    assert "stale.txt" not in _installed(target) and _leftovers(target.parent) == []


def test_model_failed_verification_keeps_previous_installation(tmp_path, small_model, monkeypatch):
    src, _ = small_model
    target = tmp_path / "data" / "models" / "minilm"
    D.import_model(src, confirmed=True, dest=target)
    before = _installed(target)
    (src / "config.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="MODEL_FILE_HASH_MISMATCH"):
        D.import_model(src, confirmed=True, dest=target)
    assert _installed(target) == before
    (src / "config.json").write_bytes(b'{"x": 1}')

    def corrupt_copy(a, b, *k, **kw):
        Path(b).write_bytes(b"corrupted in transit")
    monkeypatch.setattr(D.shutil, "copyfile", corrupt_copy)
    with pytest.raises(ValueError, match="MODEL_COPY_HASH_MISMATCH"):
        D.import_model(src, confirmed=True, dest=target)
    assert _installed(target) == before and _leftovers(target.parent) == []


def test_model_failed_swap_restores_previous_installation(tmp_path, small_model, monkeypatch):
    src, _ = small_model
    target = tmp_path / "data" / "models" / "minilm"
    D.import_model(src, confirmed=True, dest=target)
    before = _installed(target)
    real_replace = os.replace

    def failing_replace(a, b):
        if Path(a).name.startswith(".minilm-staging-"):
            raise OSError(5, "I/O error")
        return real_replace(a, b)
    monkeypatch.setattr(D.os, "replace", failing_replace)
    with pytest.raises(OSError):
        D.import_model(src, confirmed=True, dest=target)
    assert _installed(target) == before and _leftovers(target.parent) == []


def test_model_rejects_overlap_symlinks_and_unsafe_targets(tmp_path, small_model):
    src, files = small_model
    target = tmp_path / "data" / "models" / "minilm"
    D.import_model(src, confirmed=True, dest=target)
    before = _installed(target)
    for bad_dest in (src, src / "inside", tmp_path):
        with pytest.raises(ValueError, match="OVERLAP"):
            D.import_model(src, confirmed=True, dest=bad_dest)
    with pytest.raises(ValueError, match="OVERLAP"):
        D.import_model(target, confirmed=True, dest=target)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep")
    link = tmp_path / "linked-target"
    os.symlink(victim, link)
    with pytest.raises(ValueError, match="SYMLINK"):
        D.import_model(src, confirmed=True, dest=link)
    assert (victim / "keep.txt").read_text() == "keep" and len(list(victim.iterdir())) == 1
    with pytest.raises(ValueError, match="UNSAFE"):
        D.import_model(src, confirmed=True, dest=Path.home())
    #symlink into the installed model is refused
    (src / "config.json").unlink()
    os.symlink(target / "config.json", src / "config.json")
    with pytest.raises(ValueError, match="OVERLAP"):
        D.import_model(src, confirmed=True, dest=target)
    assert _installed(target) == before


def test_model_accepts_cache_style_symlinked_source_files(tmp_path, small_model):
    src, files = small_model
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    real = blobs / "abc123"
    real.write_bytes(files["sub/weights.bin"])
    (src / "sub/weights.bin").unlink()
    os.symlink(real, src / "sub/weights.bin")
    target = tmp_path / "data" / "models" / "minilm"
    D.import_model(src, confirmed=True, dest=target)
    assert not (target / "sub/weights.bin").is_symlink()
    assert (target / "sub/weights.bin").read_bytes() == files["sub/weights.bin"]


def test_model_manifest_with_unsafe_names_is_refused(tmp_path, small_model, monkeypatch):
    src, _ = small_model
    bad = tmp_path / "bad_manifest.json"
    bad.write_text(json.dumps({"files": {"../escape.bin": "0" * 64}}))
    monkeypatch.setattr(D, "MODEL_MANIFEST", bad)
    with pytest.raises(ValueError, match="UNSAFE_NAME"):
        D.import_model(src, confirmed=True, dest=tmp_path / "data" / "models" / "minilm")


#installer and launcher checks (static)

def _bat(name: str) -> list[str]:
    raw = (ROOT / name).read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    return [line.strip() for line in raw.decode("ascii").split("\r\n")]


def test_install_bat_stops_on_every_dependency_failure():
    lines = _bat("install.bat")
    pip_lines = [i for i, l in enumerate(lines) if "-m pip install -r" in l or "-m venv" in l]
    assert len(pip_lines) >= 4
    for i in pip_lines:
        assert lines[i + 1].lower() == "if errorlevel 1 goto fail", lines[i]
    success = next(i for i, l in enumerate(lines) if l.startswith("echo Installed."))
    assert all(i < success for i in pip_lines)
    fail = lines.index(":fail")
    assert "exit /b 1" in lines[fail:fail + 4] and "Installed" not in " ".join(lines[fail:])
    assert any("badvenv" in l for l in lines) and any("import numpy, scipy, sklearn, matplotlib" in l for l in lines)


def test_launch_bat_checks_the_interpreter_and_returns_its_exit_code():
    lines = _bat("launch.bat")
    text = "\n".join(lines)
    assert "sys.version_info[:2] <= (3,12)" in text
    run = next(i for i, l in enumerate(lines) if l.startswith("%PY% run.py %*"))
    assert lines[run + 1] == "exit /b %errorlevel%"
    depth = 0
    for i, l in enumerate(lines):
        depth += l.count("(") - l.count(")") if not l.startswith(("rem", "echo")) else 0
        if "%errorlevel%" in l:
            assert depth == 0, "errorlevel expanded inside a block"


def test_shell_scripts_check_existing_environment():
    install = (ROOT / "install.sh").read_text()
    launch = (ROOT / "launch.sh").read_text()
    assert "set -euo pipefail" in install and "set -euo pipefail" in launch
    assert "existing .venv" in install and ".venv uses Python" in launch
