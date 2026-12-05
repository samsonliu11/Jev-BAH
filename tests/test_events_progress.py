import json
import os
import random
import threading
import time
from pathlib import Path

import pytest

from jevbah_public import engine as E
from jevbah_public import retrieval as R
from jevbah_public.monitor import MonitorModel, RunSpec, retrieval_fraction, retrieval_text, render_lines
from jevbah_public.terminal import Style, strip_ansi


@pytest.fixture(autouse=True)
def _forbid_live_client(monkeypatch):
    import jev_bah.provider.typesafe_direct as td
    monkeypatch.setattr(td, "make_live_client", lambda *a, **k: (_ for _ in ()).throw(AssertionError("live client built in a test")))


def custom(n, out, **kw):
    return E.RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=n, custom_label="test",
                       output_dir=str(out), **kw)


def fake_events(tmp_path, n=30):
    events = []
    s = E.run(custom(n, tmp_path), sink=events.append)
    return s, events


#engine: one run at a time, every event carries run_id, phase and seq
def test_engine_refuses_a_second_concurrent_run(tmp_path):
    first, release, out = threading.Event(), threading.Event(), []

    def sink(e):
        if not first.is_set():
            first.set()
            release.wait(60)
    t = threading.Thread(target=lambda: out.append(E.run(custom(10, tmp_path / "a"), sink=sink)))
    t.start()
    assert first.wait(60)
    with pytest.raises(RuntimeError, match="RUN_ALREADY_ACTIVE"):
        E.run(custom(10, tmp_path / "b"))
    release.set()
    t.join(180)
    assert out and out[0]["status"] == "TESTED_WITH_FAKE_PROVIDER"
    assert not (tmp_path / "b").exists(), "the refused run created nothing"
    assert E.run(custom(5, tmp_path / "c"))["status"] == "TESTED_WITH_FAKE_PROVIDER", "the lock is released"


def test_every_event_has_identity_phase_and_order(tmp_path):
    s, events = fake_events(tmp_path)
    assert {e["run_id"] for e in events} == {s["run_id"]}
    seqs = [e["seq"] for e in events]
    assert seqs == list(range(1, len(events) + 1))
    assert all(e.get("phase") and e.get("event_utc") and e.get("event") for e in events)
    phases = {e["phase"] for e in events}
    assert {"run", "phase_a", "phase_b", "resource"} <= phases
    for e in events:
        if e["event"] == "research_progress":
            assert e["phase"] == {"A_ONLINE": "phase_a", "B_COMPLETION": "phase_b"}[e["stage"]]


#monitor: foreign events stay rejected, duplicates and stale events are counted
def test_foreign_events_are_still_rejected(tmp_path):
    s, events = fake_events(tmp_path)
    s2, other = fake_events(tmp_path / "other", n=12)
    m = MonitorModel()
    mixed = events[:5] + other + events[5:]
    for e in mixed:
        m.apply(e)
    m.finish(s["receipt"])
    assert m.spec.run_id == s["run_id"] and m.foreign_events == len(other)
    assert m.duplicate_events == 0 and m.status == "TESTED_WITH_FAKE_PROVIDER" and m.final_problems == []


def test_reconnection_replay_does_not_double_count(tmp_path):
    s, events = fake_events(tmp_path)
    m = MonitorModel()
    cut = len(events) // 2
    for e in events[:cut]:
        m.apply(e)
    #a reconnect re-reads from an earlier offset
    for e in events[cut - 10:]:
        m.apply(json.loads(json.dumps(e)) | ({"event_utc": e["event_utc"]} if "event_utc" in e else {}))
    m.finish(s["receipt"])
    t = m.phase_totals()
    assert m.duplicate_events == 10 and t["stale_events"] == 0
    assert t["phase_a_decisions"] == 30 and t["phase_a_jev_calls"] + t["phase_b_calls"] == 30
    assert m.status == "TESTED_WITH_FAKE_PROVIDER"


def test_same_seq_with_different_content_is_a_duplicate():
    m = MonitorModel(RunSpec(round_id="X", task_count=3, kind="ONLINE_GATE_THEN_COMPLETION", run_id="r1"))
    m.apply({"run_id": "r1", "seq": 7, "event": "resource", "rss_bytes": 1})
    m.apply({"run_id": "r1", "seq": 7, "event": "resource", "rss_bytes": 2})
    assert m.duplicate_events == 1 and m.resource["rss_bytes"] == 1


def test_out_of_order_delivery_keeps_final_counts(tmp_path):
    s, events = fake_events(tmp_path)
    shuffled = events[:1] + random.Random(3).sample(events[1:], len(events) - 1)
    a, b = MonitorModel(), MonitorModel()
    for e in events:
        a.apply(e)
    for e in shuffled:
        b.apply(e)
    ta, tb = a.phase_totals(), b.phase_totals()
    for k in ("phase_a_decisions", "phase_a_jev_calls", "phase_a_bypass", "phase_b_calls", "phase_b_total"):
        assert ta[k] == tb[k], k


def test_retrieval_progress_lines_and_stale_stage_events():
    m = MonitorModel(RunSpec(round_id="X", task_count=3, kind="ONLINE_GATE_THEN_COMPLETION", run_id="r1"))
    ev = lambda seq, **k: {"run_id": "r1", "seq": seq, "event": "retrieval_progress", "phase": "retrieval", **k}  # noqa: E731
    m.apply(ev(1, stage="Encoding Skills", state="running", done=0, total=6006, unit="skills", stage_detail="tokenizing", tokenized=120))
    r = m.retrieval["Encoding Skills"]
    assert retrieval_fraction(r) is None, "tokenizing has no countable completion: indeterminate bar"
    assert retrieval_text("Encoding Skills", r) == "Encoding Skills: tokenizing 120 / 6006 skills"
    m.apply(ev(3, stage="Encoding Skills", state="running", done=1840, total=6006, unit="skills", chunks_done=2000, chunks_total=6500,
               cache="Building"))
    r = m.retrieval["Encoding Skills"]
    assert retrieval_fraction(r) == pytest.approx(1840 / 6006)
    assert retrieval_text("Encoding Skills", r) == "Encoding Skills: 1840 / 6006 skills (2000 / 6500 chunks) [index Building]"
    m.apply(ev(2, stage="Encoding Skills", state="running", done=10, total=6006, unit="skills"))
    assert m.retrieval_stale == 1 and m.retrieval["Encoding Skills"]["done"] == 1840
    m.apply(ev(4, stage="Loading MiniLM", state="running"))
    assert retrieval_fraction(m.retrieval["Loading MiniLM"]) is None
    assert retrieval_text("Loading MiniLM", m.retrieval["Loading MiniLM"]) == "Loading MiniLM: running"
    m.apply(ev(5, stage="Loading MiniLM", state="complete"))
    assert retrieval_fraction(m.retrieval["Loading MiniLM"]) == 1.0
    text = "\n".join(strip_ansi(x) for x in render_lines(m, Style("none")))
    assert "1840 / 6006 skills (2000 / 6500 chunks)" in text and "Loading MiniLM: complete" in text
    assert m.phase_totals()["stale_events"] == 1


def test_progress_throttles_counts_but_never_completions():
    out, clock = [], [0.0]
    p = R.Progress(out.append, interval=10)
    import jevbah_public.retrieval as mod
    real = mod.time.monotonic
    mod.time.monotonic = lambda: clock[0]
    try:
        for i in range(1, 50):
            p.bump("Encoding Queries", 50, "queries")
        p.bump("Encoding Queries", 50, "queries")
        p.send("Encoding Queries", "complete", 50, 50, "queries")
    finally:
        mod.time.monotonic = real
    done = [e["done"] for e in out]
    assert done[0] == 1 and done[-2:] == [50, 50] and len(done) == 3
    assert out[-1]["state"] == "complete" and all(e["event"] == "retrieval_progress" for e in out)


#gui: one launch per click sequence; events of earlier launches are dropped
tk = pytest.importorskip("tkinter")


@pytest.fixture(scope="module")
def app(tmp_path_factory, tk_root):
    tmp = tmp_path_factory.mktemp("events")
    mp = pytest.MonkeyPatch()
    mp.setenv("JEVBAH_HOME", str(tmp / "home"))
    mp.setenv("JEVBAH_OUTPUT", str(tmp / "runs"))
    from tkinter import messagebox
    mp.setattr(messagebox, "showerror", lambda *a, **k: None)
    mp.setattr(messagebox, "showinfo", lambda *a, **k: None)
    mp.setattr(messagebox, "askyesno", lambda *a, **k: False)
    from jevbah_public.gui.app import App
    a = App(tk_root)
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


def test_double_start_launches_exactly_one_run(app):
    app.v_mode.set("CUSTOM")
    app.v_custom_n.set("12")
    app.v_provider.set("FAKE")
    app.v_source.set("SYNTHETIC")
    app.v_output.set(str(app.tmp / "runs"))
    app.start_run()
    app.start_run()   #second click while the plan is still being computed
    app.root.update()
    app.start_run()
    assert pump(app, lambda: app.run_summary is not None and not app.running, 120)
    runs = [p for p in (app.tmp / "runs").iterdir() if p.is_dir()]
    assert len(runs) == 1
    assert app.monitor.foreign_events == 0 and app.dropped_events == 0
    assert app.monitor.status == "TESTED_WITH_FAKE_PROVIDER"


def test_late_events_of_an_earlier_launch_are_dropped(app):
    cfg = custom(3, app.tmp)
    old = app._begin_monitor(cfg)
    app._deliver(old, {"run_id": "run-old", "seq": 1, "event": "run_started", "kind": "ONLINE_GATE_THEN_COMPLETION",
                       "task_count": 3, "round_id": "FRESH_1000"})
    new = app._begin_monitor(cfg)
    assert new != old and app.monitor.spec is None
    before = app.dropped_events
    app._deliver(old, {"run_id": "run-old", "seq": 2, "event": "resource", "rss_bytes": 1})
    app._run_finished({"status": "X"}, old)
    assert app.dropped_events == before + 1 and app.running, "a finished signal from the old launch is ignored"
    app._deliver(new, {"run_id": "run-new", "seq": 1, "event": "run_started", "kind": "ONLINE_GATE_THEN_COMPLETION",
                       "task_count": 3, "round_id": "FRESH_1000"})
    assert app.monitor.spec.run_id == "run-new" and app.monitor.foreign_events == 0
    app._run_finished(None, new)
    assert not app.running and not app.starting


#index cache: verified .npy vectors, never pickle, atomic, clearable
np = pytest.importorskip("numpy")


def _key(**over):
    k = {"schema": R.CACHE_SCHEMA, "split": "test", "skill_count": 4, "dataset_sha256": "a" * 64, "corpus_text_sha256": "b" * 64}
    k.update(over)
    return k


def _vectors(n=4, d=8, seed=0):
    v = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_cache_round_trip_and_key_binding(tmp_path):
    c = R.CorpusCache(tmp_path)
    key, v = _key(), _vectors()
    assert c.status(key) == "Not built" and c.load(key) is None
    c.save(key, v, chunk_count=5)
    assert c.status(key) == "Cached"
    got, chunks = c.load(key)
    assert np.array_equal(got, v) and chunks == 5 and got.dtype == np.float32
    for change in ({"split": "dev"}, {"skill_count": 5}, {"dataset_sha256": "c" * 64}, {"corpus_text_sha256": "d" * 64}):
        assert c.load(_key(**change)) is None, change
    e = c.entries()
    assert len(e) == 1 and e[0]["skills"] == 4 and e[0]["split"] == "test"


def test_cache_rejects_tampered_or_invalid_vectors(tmp_path):
    c = R.CorpusCache(tmp_path)
    key = _key()
    c.save(key, _vectors(), 4)
    npy, meta, _ = c.paths(key)
    data = bytearray(npy.read_bytes())
    data[-1] ^= 0xFF
    npy.write_bytes(bytes(data))
    assert c.load(key) is None, "content no longer matches the recorded sha256"
    c.save(key, _vectors() * 3, 4)
    assert c.load(key) is None, "rows must be unit length"
    bad = _vectors()
    bad[0, 0] = np.nan
    c.save(key, bad, 4)
    assert c.load(key) is None, "non-finite values are refused"
    c.save(key, _vectors(n=3), 4)
    assert c.load(key) is None, "row count must equal the skill count"


def test_cache_never_unpickles(tmp_path):
    c = R.CorpusCache(tmp_path)
    key = _key(skill_count=2)
    npy, meta, _ = c.paths(key)
    tmp_path.mkdir(exist_ok=True)
    obj = np.empty((2, 1), dtype=object)
    obj[0, 0], obj[1, 0] = {"x": 1}, {"y": 2}
    with open(npy, "wb") as f:
        np.save(f, obj, allow_pickle=True)
    meta.write_text(json.dumps({"key": key, "sha256": R._sha(npy), "shape": [2, 1], "chunk_count": 2}))
    assert c.load(key) is None
    with pytest.raises((TypeError, ValueError)):
        c.save(key, obj, 2)
    assert c.load(key) is None


def test_cache_write_is_atomic_and_cleans_up(tmp_path, monkeypatch):
    c = R.CorpusCache(tmp_path)
    key = _key()
    real, calls = os.replace, []

    def failing_replace(a, b):
        calls.append(b)
        if str(b).endswith(".json"):
            raise OSError("disk full")
        return real(a, b)
    monkeypatch.setattr(R.os, "replace", failing_replace)
    with pytest.raises(OSError):
        c.save(key, _vectors(), 4)
    monkeypatch.setattr(R.os, "replace", real)
    assert c.status(key) == "Not built" and c.load(key) is None, "no entry without its sidecar"
    assert not list(tmp_path.glob(".partial-*"))
    c.save(key, _vectors(), 4)
    (tmp_path / "notes.txt").write_text("not ours")
    (tmp_path / ".partial-x.npy").write_bytes(b"x")
    assert c.clear() == 3 and (tmp_path / "notes.txt").exists() and c.entries() == []


def test_class_hooks_are_restored_exactly():
    class K:
        def f(self):
            return 1
    before = dict(vars(K))
    restore = R._swap(K, "f", lambda self: 2)
    assert K().f() == 2
    restore()
    assert dict(vars(K)) == before and K().f() == 1
    restore = R._swap(K, "g", lambda self: 3)
    restore()
    assert "g" not in vars(K)


#real data, opt in with two environment variables (read only)
SKILLRET = os.environ.get("JEVBAH_TEST_SKILLRET_DIR")
MODEL = os.environ.get("JEVBAH_TEST_MODEL_DIR")


@pytest.mark.skipif(not (SKILLRET and MODEL), reason="set JEVBAH_TEST_SKILLRET_DIR and JEVBAH_TEST_MODEL_DIR to run")
def test_real_skillret_fake_run_progress_and_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("JEVBAH_HOME", str(tmp_path / "home"))
    timings, results = {}, {}
    for label in ("first", "cached"):
        events = []
        t = time.monotonic()
        s = E.run(custom(40, tmp_path / label, candidate_source="SKILLRET_LOCAL", skillret_dir=SKILLRET, model_dir=MODEL),
                  sink=events.append)
        timings[label] = time.monotonic() - t
        m = MonitorModel()
        for e in events:
            m.apply(e)
        m.finish(s["receipt"])
        assert s["status"] == "TESTED_WITH_FAKE_PROVIDER" and m.status == "TESTED_WITH_FAKE_PROVIDER"
        assert m.foreign_events == 0 and m.duplicate_events == 0 and m.phase_totals()["stale_events"] == 0
        assert all(m.retrieval.get(st, {}).get("state") == "complete" for st in R.STAGES), m.retrieval
        enc = m.retrieval["Encoding Skills"]
        assert enc["done"] == enc["total"] and enc["unit"] == "skills"
        assert m.retrieval["Encoding Queries"]["done"] == 40
        results[label] = (m.retrieval["Index"]["cache"], json.loads((Path(s["run_dir"]) / "rag/candidates.json").read_text())
                          if (Path(s["run_dir"]) / "rag/candidates.json").is_file() else None)
    assert results["first"][0] == "Building" and results["cached"][0] == "Verified"
    if results["first"][1] is not None:
        strip = lambda b: [{k: v for k, v in r.items() if k != "rag_seconds"} for r in b["records"]]  # noqa: E731
        assert strip(results["first"][1]) == strip(results["cached"][1])
    print("timings", timings)
