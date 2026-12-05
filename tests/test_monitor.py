import gzip
import json
import random

from conftest import FIXTURE_EVENTS, FIXTURE_RECEIPT
from jevbah_public.monitor import MonitorModel, RunSpec, render_lines
from jevbah_public.terminal import Style, strip_ansi


def events():
    with gzip.open(FIXTURE_EVENTS, "rt") as f:
        return [json.loads(x) for x in f]


def spec(n=1000, kind="ONLINE_GATE_THEN_COMPLETION", run_id="research-FRESH_1000-SANITIZED-FIXTURE"):
    return RunSpec(round_id="FRESH_1000", task_count=n, kind=kind, run_id=run_id, provider="REPLAY")


def test_fixture_replay_phase_totals_and_status():
    m = MonitorModel(spec())
    for e in events():
        m.apply(e)
    t = m.phase_totals()
    assert (t["phase_a_decisions"], t["phase_a_jev_calls"], t["phase_a_bypass"]) == (1000, 653, 347)
    assert (t["phase_b_calls"], t["phase_b_total"], t["total_physical"]) == (347, 347, 1000)
    assert t["stale_events"] == 0
    status = m.finish(json.loads(FIXTURE_RECEIPT.read_text()))
    assert status == "LIVE_COMPLETED" and m.final_problems == []


def test_fresh_kind_is_bound_not_protocol_not_bound():
    m = MonitorModel(spec())
    assert m.binding_problem is None


def test_unbound_reports_protocol_not_bound():
    m = MonitorModel()
    assert m.binding_problem == "PROTOCOL_NOT_BOUND"
    m.finish(json.loads(FIXTURE_RECEIPT.read_text()))
    assert "PROTOCOL_NOT_BOUND" in m.final_problems and "UNKNOWN" in m.status


def test_unknown_kind_is_explicit():
    m = MonitorModel(spec(kind="SOMETHING_NEW"))
    assert m.binding_problem == "PROTOCOL_KIND_UNSUPPORTED:SOMETHING_NEW"


def test_phase_b_progress_is_not_dropped_after_phase_a():
    m = MonitorModel(spec())
    for e in events():
        m.apply(e)
    assert m.stages["B_COMPLETION"].completed == 347
    assert "Phase B" in " ".join(strip_ansi(x) for x in render_lines(m, Style("none")))


def test_out_of_order_and_duplicate_events_within_a_phase():
    evs = [e for e in events() if e["event"] == "research_progress"]
    shuffled = evs[:]
    random.Random(7).shuffle(shuffled)
    m = MonitorModel(spec())
    for e in shuffled + evs[:50]:
        m.apply(e)
    t = m.phase_totals()
    assert t["duplicate_events"] == 50
    assert t["phase_a_jev_calls"] == 653 and t["phase_b_calls"] == 347   #order independent
    assert t["stale_events"] > 0


def test_foreign_run_events_are_ignored():
    m = MonitorModel(spec())
    m.apply({"event": "research_progress", "run_id": "someone-else", "stage": "A_ONLINE", "completed": 999, "total": 1000})
    assert m.foreign_events == 1 and "A_ONLINE" not in m.stages


def test_counts_are_computed_not_hardcoded():
    m = MonitorModel(spec(n=10, run_id="r"))
    routes = ["JEV", "RAG", "JEV", "JEV", "RAG", "JEV", "RAG", "RAG", "RAG", "JEV"]
    phys = 0
    for i, r in enumerate(routes, 1):
        phys += r == "JEV"
        m.apply({"event": "research_progress", "run_id": "r", "seq": i, "stage": "A_ONLINE", "completed": i, "total": 10,
                 "task_id": f"t{i}", "routing": {"AGREEMENT_GATE": {"route": r}}, "physical_requests": phys})
    for j in range(1, 6):
        m.apply({"event": "research_progress", "run_id": "r", "seq": 10 + j, "stage": "B_COMPLETION", "completed": j, "total": 5,
                 "task_id": f"b{j}", "physical_requests": phys + j})
    t = m.phase_totals()
    assert (t["phase_a_jev_calls"], t["phase_a_bypass"], t["phase_b_calls"], t["total_physical"]) == (5, 5, 5, 10)
    receipt = {"status": "TESTED_WITH_FAKE_PROVIDER", "fake_provider": True, "reconciled": True, "unknown_usd": "0", "run_id": "r",
               "round_id": "FRESH_1000", "tasks_completed": 10, "physical_requests": 10, "ledger_rows": 10,
               "design": "ONLINE_PRIMARY_THEN_COUNTERFACTUAL_COMPLETION", "stage_a_physical_requests": 5}
    assert m.finish(receipt) == "TESTED_WITH_FAKE_PROVIDER"


def test_dispatch_not_equal_routes_is_flagged():
    m = MonitorModel(spec(n=2, run_id="r"))
    for i, r in enumerate(["JEV", "RAG"], 1):
        m.apply({"event": "research_progress", "run_id": "r", "seq": i, "stage": "A_ONLINE", "completed": i, "total": 2,
                 "task_id": f"t{i}", "routing": {"AGREEMENT_GATE": {"route": r}}, "physical_requests": 1})
    receipt = {"status": "LIVE_COMPLETED", "fake_provider": False, "verified_execution": True, "reconciled": True, "unknown_usd": "0",
               "run_id": "r", "round_id": "FRESH_1000", "tasks_completed": 2, "physical_requests": 2, "real_paid_requests": 2,
               "ledger_rows": 2, "design": "ONLINE_PRIMARY_THEN_COUNTERFACTUAL_COMPLETION", "stage_a_physical_requests": 2}
    m.finish(receipt)
    assert "STAGE_A_DISPATCH_NOT_EQUAL_ROUTES" in m.final_problems


def test_unknown_money_is_never_treated_as_zero():
    m = MonitorModel(spec())
    for e in events():
        m.apply(e)
    r = json.loads(FIXTURE_RECEIPT.read_text())
    r.pop("unknown_usd")
    m.finish(r)
    assert "UNKNOWN_USD_NOT_ZERO_OR_MISSING" in m.final_problems


def test_paired_kind_and_binding_from_run_started():
    m = MonitorModel()
    m.apply({"event": "run_started", "run_id": "p", "seq": 1, "round_id": "FINAL_1000", "kind": "PAIRED_H0_H1", "task_count": 3,
             "provider": "FAKE", "request_cap": 3})
    assert m.bound and m.spec.kind == "PAIRED_H0_H1"
    for i in range(1, 4):
        m.apply({"event": "research_progress", "run_id": "p", "seq": 1 + i, "completed": i, "total": 3, "physical_requests": i,
                 "settled_usd": "0.0001", "unknown_usd": "0"})
    assert m.phase_totals()["paired_completed"] == 3 and m.ledger["unknown_usd"] == "0"
    text = " ".join(strip_ansi(x) for x in render_lines(m, Style("none")))
    assert "SYNTHETIC" in text and "Paired H0/H1" in text
