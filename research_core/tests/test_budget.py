import sqlite3
import time

from jev_bah.controller.budget_guard import BudgetGuard, OneTimeAuthorization
from jev_bah.runtime.ledger_adapter import read_programme_ledger


def test_zero_paid_build_always_blocks():
    guard = BudgetGuard(40.0, 1.0, 0.0, paid_api_allowed=False)
    assert guard.admit(0.01) == (False, "PAID_API_ALLOWED=false")


def test_global_budget_and_authorization_are_separate():
    guard = BudgetGuard(40.0, 39.5, 0.2, paid_api_allowed=True)
    assert guard.admit(0.1)[1] == "ONE_TIME_AUTHORIZATION_REQUIRED"
    auth1 = OneTimeAuthorization("a1", "run", time.time() + 60, 1.0, "p1")
    auth2 = OneTimeAuthorization("a2", "run", time.time() + 60, 1.0, "p1")
    assert guard.admit(0.4, authorization=auth1, run_id="run", price_version="p1")[1] == "GLOBAL_BUDGET_EXCEEDED"
    assert guard.admit(0.1, authorization=auth2, run_id="run", price_version="p1")[0]


def test_ledger_reader_is_read_only(tmp_path):
    path = tmp_path / "ledger.sqlite"
    db = sqlite3.connect(path)
    db.executescript("create table metadata(key text primary key,value text not null);"
                     "create table program_requests(key text primary key,phase text,run_binding text,local_key text,"
                     "state text,physical integer,reserve_input integer,reserve_output integer,reserve_usd text,"
                     "input_tokens integer,output_tokens integer,usd text,error text,reserved_at text,settled_at text);"
                     "insert into metadata values('opening_spend_usd','1.5');"
                     "insert into metadata values('binding','fixture');")
    db.commit(); db.close()
    before = path.read_bytes()
    snapshot = read_programme_ledger(path, allow_unanchored_test=True)
    assert snapshot.total_spend_usd == 1.5 and path.read_bytes() == before

