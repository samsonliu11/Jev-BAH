import json
import shutil

import pytest

from jevbah_public import offline as O


@pytest.fixture(scope="module")
def result():
    return O.reproduce()


def test_all_reproduction_checks_pass(result):
    assert result["status"] == "REPRODUCED", [c for r in result["rounds"].values() for c in r["checks"] if c["status"] != "PASS"]
    assert result["checks_passed"] == result["checks_total"] == 8


def test_headline_matches_reported_values(result):
    h = O.headline(result)
    assert (h["phase_a_jev_calls"], h["phase_a_bypass"], h["phase_b_completion_calls"]) == (653, 347, 347)
    assert (h["always_rag_hit_at_1"], h["always_jev_hit_at_1"], h["online_agreement_gate_hit_at_1"], h["oracle_two_action_hit_at_1"]) == (0.609, 0.771, 0.769, 0.818)
    assert h["repair_regression_matrix"] == {"both": 562, "rag_only": 47, "jev_only": 209, "neither": 182}
    assert h["H2_decision"] == "CONFIRMED" and h["H3_decision_at_392"] == "NOT_CONFIRMED"
    assert h["H1_ci95"] == pytest.approx([-0.01, 0.006])


def test_a_changed_record_is_detected(tmp_path, monkeypatch):
    dst = tmp_path / "frozen_records"
    shutil.copytree(O.RECORDS, dst)
    path = dst / "FRESH_1000_paired_derived.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["jev_correct"] = 1 - rows[0]["jev_correct"]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(O, "RECORDS", dst)
    res = O.reproduce(rounds=("FRESH_1000",))
    assert res["status"] == "NOT_REPRODUCED"


def test_budget_curve_endpoints(result):
    c = O.budget_curve()
    for ys in c["curves"].values():
        assert ys[0] == pytest.approx(c["always_rag"]) and ys[-1] == pytest.approx(c["always_jev"])


def test_figures_and_tables(result, tmp_path):
    from jevbah_public.figures import generate_offline, export_tables
    figs = generate_offline(result, tmp_path / "fig", formats=("png", "svg", "pdf"))
    assert len(figs["files"]) == 18
    assert all((tmp_path / "fig" / f).stat().st_size > 1000 for f in figs["files"])
    tables = export_tables(result, tmp_path / "tab")
    assert "reproduction_checks.csv" in tables


def test_property_checks_pass(result):
    for rid, r in result["rounds"].items():
        assert r["property_checks"] and all(c["status"] == "PASS" for c in r["property_checks"]), rid


def test_property_checks_detect_broken_premises(tmp_path, monkeypatch):
    dst = tmp_path / "frozen_records"
    shutil.copytree(O.RECORDS, dst)
    path = dst / "FRESH_1000_paired_derived.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    a = next(i for i, r in enumerate(rows) if r["jev_stage"] == "A")
    rows[a]["jev_stage"] = "B"                     #phase a dispatch relabelled as phase b
    rows[1]["candidates"] = rows[1]["candidates"][:19] + [rows[1]["candidates"][0]]   #duplicate candidate
    rows[2]["jev_usd"] = "1.0"                     #settled cost differs from the ledger
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(O, "RECORDS", dst)
    failed = {c["check"].split(":")[0] for c in O.property_checks("FRESH_1000") if c["status"] == "FAIL"}
    assert {"finite candidate space", "internal ledger exposure", "finite phase-level termination"} <= failed
