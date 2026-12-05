import json
import threading

import pytest

from jevbah_public import engine as E
from jevbah_public.budget import BudgetLimits
from jevbah_public.monitor import MonitorModel


@pytest.fixture(autouse=True)
def _forbid_live_client(monkeypatch):
    import jev_bah.provider.typesafe_direct as td
    monkeypatch.setattr(td, "make_live_client", lambda *a, **k: (_ for _ in ()).throw(AssertionError("live client built in a test")))


def custom(n, tmp_path, **kw):
    return E.RunConfig(provider_mode="FAKE", experiment_mode="CUSTOM", custom_task_count=n, custom_label="test",
                       output_dir=str(tmp_path), **kw)


def run_with_monitor(cfg):
    events = []
    s = E.run(cfg, sink=events.append)
    m = MonitorModel()
    for e in events:
        m.apply(e)
    m.finish(s["receipt"])
    return s, m, events


@pytest.mark.parametrize("pure", [False, True])
def test_fake_fresh_design_end_to_end(tmp_path, monkeypatch, pure):
    import jevbah_public.fake_provider as fp
    if pure:
        monkeypatch.setattr(fp, "sdk_available", lambda: False)
    elif not fp.sdk_available():
        pytest.skip("typesafe-sdk not installed: the SDK mock-transport variant needs it (the pure-Python variant still runs)")
    s, m, events = run_with_monitor(custom(40, tmp_path))
    assert s["status"] == "TESTED_WITH_FAKE_PROVIDER" and s["evidence_class"] == "SYNTHETIC"
    assert s["reconciled"] is True and s["unknown_usd"] == "0" and s["real_paid_requests"] == 0
    assert s["fake_transport"] == ("pure-python" if pure else "typesafe-sdk-mock-transport")
    t = m.phase_totals()
    assert t["phase_a_decisions"] == 40 and t["phase_a_jev_calls"] == s["stage_a_physical_requests"]
    assert t["phase_a_jev_calls"] + t["phase_b_calls"] == 40 == s["physical_requests"]
    assert m.status == "TESTED_WITH_FAKE_PROVIDER" and m.final_problems == []
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and all(isinstance(x, int) for x in seqs)
    assert {e["run_id"] for e in events} == {s["run_id"]}
    folder = tmp_path / s["run_id"]
    assert (folder / "execution/ONLINE_SEAL.json").is_file() and (folder / "execution/confirmatory_analysis.json").is_file()
    summary = json.loads((folder / "PUBLIC_RUN_SUMMARY.json").read_text())
    assert "SYNTHETIC" in summary["warning"]


def test_cancel_stops_between_tasks_and_reconciles(tmp_path):
    c = threading.Event()
    c.set()
    s = E.run(custom(20, tmp_path), cancel=c)
    assert s["status"] == "CANCELLED_BY_USER"
    assert s["reconciled"] is True and s["unknown_usd"] == "0"
    assert s["physical_requests"] <= 1


def test_user_request_limit_on_online_design(tmp_path):
    s = E.run(custom(30, tmp_path, limits=BudgetLimits(max_requests=5)))
    assert s["status"] == "STOPPED_AT_USER_LIMIT" and s["physical_requests"] == 5 and s["unknown_usd"] == "0"


def test_user_request_limit_on_paired_design(tmp_path):
    cfg = E.RunConfig(provider_mode="FAKE", round_id="FINAL_1000", output_dir=str(tmp_path), limits=BudgetLimits(max_requests=3))
    s = E.run(cfg)
    assert s["status"] == "STOPPED_AT_USER_LIMIT" and s["physical_requests"] == 3 and s["reconciled"] is True


@pytest.mark.parametrize("kind", ["server_error", "rate_limited", "auth_failed", "malformed", "timeout", "wrong_model"])
def test_provider_failures_stop_without_retry(tmp_path, kind):
    s = E.run(custom(10, tmp_path, fake_failures={3: kind}))
    assert s["status"] not in ("TESTED_WITH_FAKE_PROVIDER", "LIVE_COMPLETED")
    assert s["receipt"]["fake_calls"] == 3, "a failed request must never be retried automatically"
    assert s["unknown_usd"] is not None


def test_live_is_blocked_without_requirements(tmp_path):
    with pytest.raises(ValueError, match="RUN_BLOCKED"):
        E.run(E.RunConfig(provider_mode="LIVE", output_dir=str(tmp_path)))
    p = E.plan(E.RunConfig(provider_mode="LIVE", candidate_source="SKILLRET_LOCAL", limits=BudgetLimits(1000, "1.376256")))
    assert any("SKILLRET_DATA_NOT_VERIFIED" in x for x in p["problems"]) and "confirmation_phrase" in p


def test_failure_injection_is_fake_only(tmp_path):
    with pytest.raises(ValueError):
        E.run(E.RunConfig(provider_mode="LIVE", fake_failures={1: "server_error"}, output_dir=str(tmp_path)))


def test_model_substitution_is_refused():
    p = E.plan(E.RunConfig(provider_mode="FAKE", model="jev-9.9.9"))
    assert any("MODEL_NOT_THE_PAPER_MODEL" in x for x in p["problems"])


def test_resource_sample_units():
    rss, kind = E.rss_bytes()
    assert rss is None or rss > 1_000_000
    assert kind in ("current", "peak", "unavailable")
