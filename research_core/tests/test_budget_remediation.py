"""Synthetic billing and budget regression tests; never constructs an internet client."""
from decimal import Decimal
import json
import sqlite3
import time
from pathlib import Path

import pytest

from jev_bah.controller.budget_guard import (
    INPUT_ONLY_PRICE_VERSION, INPUT_PRICE, INPUT_CONTEXT_CEILING,
    OneTimeAuthorization, ProgrammeBudgetLedger, token_cost,
)
from jev_bah.provider.gateway import PaidCallBlocked, ProviderGateway, ReconciliationRequired
from jev_bah.runtime.resume import ResponseJournal


class SyntheticProvider:
    """No network, no credentials; yields controlled output and usage or a controlled exception."""
    def __init__(self, input_tokens=1000, output_tokens=120, error=None):
        self.input_tokens, self.output_tokens, self.error = input_tokens, output_tokens, error
        self.calls = 0
    def choice(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        usage = {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}
        return {"selected_choice": "a", "model": kwargs.get("model", "jev-1.14.0"), "_usage": usage}


@pytest.fixture
def ledger_factory(tmp_path, monkeypatch):
    made=[]
    def make(*, version=INPUT_ONLY_PRICE_VERSION, ip=Decimal("0.042"), op=Decimal("0"),
             input_cap=10**9, output_cap=10**9, request_cap=500, run_cap=Decimal("0.688128"), opening="0"):
        path=tmp_path/f"ledger-{len(made)}.sqlite"
        with sqlite3.connect(path) as db:
            db.executescript("""
              create table metadata(key text primary key,value text not null);
              create table program_requests(
                key text primary key,phase text,run_binding text,local_key text,state text,physical integer,
                reserve_input integer,reserve_output integer,reserve_usd text,input_tokens integer,
                output_tokens integer,usd text,error text,reserved_at text,settled_at text);
            """)
            db.execute("insert into metadata values('binding','test')")
            db.execute("insert into metadata values('opening_spend_usd',?)",(str(opening),))
        st=path.stat()
        Path(str(path)+".anchor.json").write_text(json.dumps({
          "schema":"jev-bah-program-budget-anchor-1","program_id":"jev-bah-programme-2026",
          "ledger_instance_id":"jev-bah-programme-ledger-v1","binding":"test","opening_spend_usd":str(opening),
          "sqlite_device":st.st_dev,"sqlite_inode":st.st_ino}))
        monkeypatch.setattr(ProgrammeBudgetLedger,"CANONICAL_PATH",path)
        led=ProgrammeBudgetLedger(path,expected_binding="test",programme_cap_usd=40,
          input_token_cap=input_cap,output_token_cap=output_cap,request_cap=request_cap,
          per_run_cap_usd=run_cap,price_version=version,input_price_per_million=ip,
          output_price_per_million=op,phase="TEST_REMEDIATION",writes_enabled=True)
        made.append(led);return led
    return make


def make_auth(run="test-run", maximum="0.688128", price=INPUT_ONLY_PRICE_VERSION, count=500):
    return OneTimeAuthorization("auth-"+run,run,time.time()+120,maximum,price,count)


def call(ledger, provider, auth, *, input_upper=INPUT_CONTEXT_CEILING, output_upper=0, journal_path=None):
    journal=ResponseJournal(journal_path or (Path(ledger.path).parent/(auth.run_id+".journal")),{"run_id":auth.run_id})
    return ProviderGateway(provider,paid_api_allowed=True,ledger=ledger,authorization=auth,run_id=auth.run_id,
      input_upper=input_upper,output_upper=output_upper,journal=journal)


REQUEST={"query":"short query","options":{"a":"candidate"},"context":{},"model":"jev-1.14.0"}


def test_official_free_output_price_accepts_nonzero_usage_and_reserves_full_input(ledger_factory):
    ledger=ledger_factory();provider=SyntheticProvider(input_tokens=2500,output_tokens=900);auth=make_auth()
    gateway=call(ledger,provider,auth)
    gateway.choice(**REQUEST)
    with sqlite3.connect(ledger.path) as db:
        row=db.execute("select reserve_input,reserve_output,reserve_usd,input_tokens,output_tokens,usd from program_requests").fetchone()
    assert row==(32768,0,"0.001376256",2500,900,"0.000105")
    assert provider.calls==1


def test_nonzero_synthetic_output_price_is_in_exact_decimal_reservation(ledger_factory):
    version="synthetic-billing-test-v1";ip=Decimal("0.042");op=Decimal("0.20")
    cost=token_cost(8192,1024,ip,op)
    assert cost==Decimal("0.000548864")
    ledger=ledger_factory(version=version,ip=ip,op=op,request_cap=1,run_cap=Decimal("0.001"))
    auth=make_auth("priced",str(cost),version,1);provider=SyntheticProvider(1024,512)
    call(ledger,provider,auth,input_upper=8192,output_upper=1024).choice(**REQUEST)
    with sqlite3.connect(ledger.path) as db:
        reserved,settled,out=db.execute("select reserve_usd,usd,output_tokens from program_requests").fetchone()
    assert reserved==str(cost) and Decimal(settled)==token_cost(1024,512,ip,op) and out==512


def test_output_usage_over_declared_paid_bound_becomes_unknown(ledger_factory):
    version="synthetic-billing-test-v2";ip=Decimal("0.042");op=Decimal("0.20")
    max_cost=token_cost(8192,1024,ip,op);ledger=ledger_factory(version=version,ip=ip,op=op,request_cap=1)
    auth=make_auth("output-overrun",str(max_cost),version,1);provider=SyntheticProvider(1024,1025)
    with pytest.raises(ValueError,match="token reservation premise violated"):
        call(ledger,provider,auth,input_upper=8192,output_upper=1024).choice(**REQUEST)
    with sqlite3.connect(ledger.path) as db:
        state,physical,reserve,charge=db.execute("select state,physical,reserve_usd,usd from program_requests").fetchone()
    assert (state,physical,reserve,charge)==("charged_unknown",1,str(max_cost),str(max_cost))


def test_unknown_usage_is_not_zero_or_resettled(ledger_factory):
    ledger=ledger_factory();provider=SyntheticProvider();auth=make_auth()
    def missing(**kwargs):
        provider.calls+=1;return {"selected_choice":"a","_usage":None}
    provider.choice=missing
    with pytest.raises(ReconciliationRequired):call(ledger,provider,auth).choice(**REQUEST)
    with sqlite3.connect(ledger.path) as db:
        state,reserve,charge=db.execute("select state,reserve_usd,usd from program_requests").fetchone()
    assert (state,reserve,charge)==("charged_unknown","0.001376256","0.001376256")


def test_timeout_after_dispatch_keeps_full_possible_charge_and_no_retry(ledger_factory):
    ledger=ledger_factory();provider=SyntheticProvider(error=TimeoutError("synthetic after-send timeout"));auth=make_auth()
    with pytest.raises(ReconciliationRequired):call(ledger,provider,auth).choice(**REQUEST)
    with pytest.raises((ValueError,ReconciliationRequired,PaidCallBlocked)):
        call(ledger,provider,auth).choice(**REQUEST)
    with sqlite3.connect(ledger.path) as db:
        state,physical,reserve,charge,error=db.execute("select state,physical,reserve_usd,usd,error from program_requests").fetchone()
    assert (state,physical,reserve,charge)==("charged_unknown",1,"0.001376256","0.001376256")
    assert provider.calls==1 and error


def test_price_configuration_mismatch_fails_closed(ledger_factory):
    with pytest.raises(ValueError,match="unexpected price"):
        ledger_factory(version=INPUT_ONLY_PRICE_VERSION,ip=Decimal("0.042"),op=Decimal("0.001"))


def test_input_serialization_overflow_refuses_before_reservation(ledger_factory):
    ledger=ledger_factory();provider=SyntheticProvider();auth=make_auth()
    with pytest.raises(PaidCallBlocked,match="REQUEST_EXCEEDS_RESERVED_INPUT_TOKEN_BOUND"):
        call(ledger,provider,auth,input_upper=32768,output_upper=0).choice(**{**REQUEST,"query":"x"*40000})
    assert provider.calls==0
    with sqlite3.connect(ledger.path) as db:assert db.execute("select count(*) from program_requests").fetchone()[0]==0


def test_budget_exhaustion_blocks_before_provider(ledger_factory):
    ledger=ledger_factory(run_cap=Decimal("0.001"));provider=SyntheticProvider();auth=make_auth(maximum="0.001")
    with pytest.raises(ValueError,match="authorization amount exceeded"):
        call(ledger,provider,auth).choice(**REQUEST)
    assert provider.calls==0
    with sqlite3.connect(ledger.path) as db:assert db.execute("select count(*) from program_requests").fetchone()[0]==0


def test_duplicate_request_identity_replays_without_second_dispatch(ledger_factory):
    ledger=ledger_factory();provider=SyntheticProvider();auth=make_auth()
    first=call(ledger,provider,auth).choice(**REQUEST)
    second=call(ledger,provider,auth).choice(**REQUEST)
    assert second==first
    assert provider.calls==1
    with sqlite3.connect(ledger.path) as db:assert db.execute("select count(*) from program_requests").fetchone()[0]==1


def test_ledger_settlement_failure_keeps_reserved_exposure(ledger_factory):
    ledger=ledger_factory();provider=SyntheticProvider();auth=make_auth()
    with sqlite3.connect(ledger.path) as db:
        db.execute("create trigger fail_settle before update of input_tokens on program_requests begin select raise(abort,'synthetic settlement failure'); end")
    with pytest.raises(ReconciliationRequired):call(ledger,provider,auth).choice(**REQUEST)
    with sqlite3.connect(ledger.path) as db:
        state,physical,reserve,charge=db.execute("select state,physical,reserve_usd,usd from program_requests").fetchone()
    assert (state,physical,reserve,charge)==("charged_unknown",1,"0.001376256","0.001376256")
    assert provider.calls==1


def test_reservation_rounding_is_exact_decimal_and_max_is_recomputed():
    one=token_cost(32768,0,Decimal("0.042"),Decimal("0"))
    assert one==Decimal("0.001376256")
    assert 1000*one==Decimal("1.376256000")
    assert token_cost(32768,32768,Decimal("0.042"),Decimal("0"))==one
