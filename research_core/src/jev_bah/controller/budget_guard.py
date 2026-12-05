"""Transactional admission controls for zero-cost tests and explicitly authorized paid runs.

The production programme ledger is never opened by this writer in V9 remediation. Tests use a
temporary SQLite ledger with the same reserve -> dispatch -> settle state machine.
"""
from __future__ import annotations

import os

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
import json
import math
from pathlib import Path
import sqlite3
import threading
import time

from ..common import digest

INPUT_ONLY_PRICE_VERSION = "typesafe-jev-1.14.0-input-only-r2"
INPUT_PRICE = Decimal("0.042")
INPUT_CONTEXT_CEILING = 32768
PILOT_REQUEST_LIMIT = 500
PILOT_BILLING_CEILING = Decimal("0.688128")
ZERO = Decimal(0)


def usd(value, field="amount"):
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, float, int)):
        raise ValueError(f"{field} must be a finite nonnegative decimal")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{field} must be a finite nonnegative decimal") from None
    #preserve the full precision of historical text entries
    if not result.is_finite() or not ZERO <= result <= 1_000_000 or result.as_tuple().exponent < -30:
        raise ValueError(f"{field} must be a finite nonnegative decimal of supported precision")
    return result


def token_cost(input_tokens, output_tokens, input_price, output_price):
    if any(type(value) is not int or not 0 <= value <= 2**63 - 1 for value in (input_tokens, output_tokens)):
        raise ValueError("known nonnegative integer usage required")
    with localcontext() as context:
        context.prec = 64
        return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def row_money(state, reserved, settled, physical):
    """Return billed and outstanding USD. An uncertain row retains at least its reserve."""
    reserve = usd(reserved, "ledger reserve")
    charge = usd(settled, "ledger charge") if settled is not None else None
    if type(physical) is not int or physical not in (0, 1):
        raise ValueError("invalid ledger physical flag")
    if state == "done" and physical == 1 and charge is not None:
        return charge, ZERO
    if state == "not_sent" and physical == 0 and charge in (ZERO, None):
        return ZERO, ZERO
    if state in {"reserved", "dispatched", "unknown", "charged_unknown"}:
        if state in {"dispatched", "charged_unknown"} and physical != 1:
            raise ValueError("ledger dispatch state does not match its physical flag")
        return ZERO, max(reserve, charge if charge is not None else ZERO)
    raise ValueError("invalid ledger state or missing settlement")


def _amount(value: float, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return float(value)


@dataclass
class OneTimeAuthorization:
    authorization_id: str
    run_id: str
    expires_at: float
    max_usd: float | Decimal | str
    price_version: str
    max_requests: int = 1

    def terms(self) -> dict:
        """The immutable terms recorded by the ledger at first use; later uses must present identical terms."""
        #retain historical local_key encoding for old protocol authorizations
        ceiling = str(usd(self.max_usd)) if self.price_version == INPUT_ONLY_PRICE_VERSION else repr(float(self.max_usd))
        return {"run_id": self.run_id, "expires_at": repr(float(self.expires_at)), "max_usd": ceiling,
                "price_version": self.price_version, "max_requests": self.max_requests}

    def validate(self, *, run_id: str, amount: float, price_version: str) -> None:
        if not self.authorization_id or not self.run_id or self.run_id != run_id:
            raise ValueError("authorization is not bound to this run")
        if type(self.max_requests) is not int or self.max_requests < 1:
            raise ValueError("authorization request ceiling must be a positive integer")
        if not math.isfinite(self.expires_at) or time.time() >= self.expires_at:
            raise ValueError("authorization expired")
        if not self.price_version or self.price_version != price_version:
            raise ValueError("authorization price version mismatch")
        if usd(self.max_usd, "authorization max") < usd(amount):
            raise ValueError("authorization amount exceeded")


class TransactionalBudgetLedger:
    """Persistent mock/test ledger. Every mutation is a BEGIN IMMEDIATE transaction."""

    def __init__(self, path: str | Path, *, programme_cap_usd: float, input_token_cap: int,
                 output_token_cap: int, request_cap: int, per_run_cap_usd: float, price_version: str,
                 input_price_per_million: float | None = None, output_price_per_million: float | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.programme_cap_usd = _amount(programme_cap_usd, "programme cap")
        self.per_run_cap_usd = _amount(per_run_cap_usd, "per-run cap")
        if any(type(v) is not int or v < 0 for v in (input_token_cap, output_token_cap, request_cap)):
            raise ValueError("nonnegative integer token/request caps required")
        if not isinstance(price_version, str) or not price_version.strip():
            raise ValueError("valid price version required")
        self.input_token_cap, self.output_token_cap = input_token_cap, output_token_cap
        self.request_cap, self.price_version = request_cap, price_version
        if (input_price_per_million is None) != (output_price_per_million is None):
            raise ValueError("both prices or neither required")
        self.input_price = None if input_price_per_million is None else _amount(input_price_per_million, "input price")
        self.output_price = None if output_price_per_million is None else _amount(output_price_per_million, "output price")
        if self.input_price is not None and self.input_price <= 0:
            raise ValueError("positive input price required")
        with self._transaction() as db:
            db.execute("create table if not exists metadata(key text primary key,value text not null)")
            db.execute("""create table if not exists requests(
                request_id text primary key, run_id text not null, authorization_id text not null,
                price_version text not null, state text not null, physical integer not null default 0,
                reserve_usd real not null, reserve_input integer not null, reserve_output integer not null,
                settled_usd real, input_tokens integer, output_tokens integer, error text,
                created_at real not null, settled_at real)""")
            db.execute("""create table if not exists authorizations(
                authorization_id text primary key, run_id text not null, terms text not null, first_used_at real not null)""")
            expected = {"programme_cap_usd": repr(self.programme_cap_usd),
                        "per_run_cap_usd": repr(self.per_run_cap_usd),
                        "input_token_cap": str(input_token_cap), "output_token_cap": str(output_token_cap),
                        "request_cap": str(request_cap), "price_version": price_version,
                        "input_price_per_million": repr(self.input_price),
                        "output_price_per_million": repr(self.output_price)}
            previous = dict(db.execute("select key,value from metadata"))
            if previous and previous != expected:
                raise ValueError("budget ledger binding mismatch")
            db.executemany("insert or ignore into metadata values(?,?)", expected.items())

    def _transaction(self):
        ledger = self
        class Transaction:
            def __enter__(self):
                self.db = sqlite3.connect(ledger.path, timeout=30, isolation_level=None)
                self.db.row_factory = sqlite3.Row
                self.db.execute("begin immediate")
                return self.db
            def __exit__(self, kind, value, traceback):
                self.db.execute("rollback" if kind else "commit")
                self.db.close()
        return Transaction()

    @staticmethod
    def _exposure(row) -> float:
        return float(row["settled_usd"] if row["settled_usd"] is not None else row["reserve_usd"])

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Price a token count with the price table bound into this ledger (unknown price => no paid dispatch)."""
        if self.input_price is None or self.output_price is None:
            raise ValueError("ledger has no bound price table")
        if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens)):
            raise ValueError("nonnegative integer token counts required")
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000

    @staticmethod
    def _consume_authorization(db, authorization: OneTimeAuthorization, run_id: str, amount: float, rows,
                               exposure_of, auth_of, run_of) -> None:
        """Bind the authorization to one run at first use; enforce its cumulative USD and request ceilings."""
        terms = json.dumps(authorization.terms(), sort_keys=True)
        known = db.execute("select run_id, terms from authorizations where authorization_id=?",
                           (authorization.authorization_id,)).fetchone()
        if known is not None and (known[0] != run_id or known[1] != terms):
            raise ValueError("one-time authorization already bound to another run or to different terms")
        mine = [row for row in rows if auth_of(row) == authorization.authorization_id]
        if any(run_of(row) != run_id for row in mine):
            raise ValueError("one-time authorization already bound to another run")
        if len(mine) + 1 > authorization.max_requests:
            raise ValueError("one-time authorization already consumed")
        if sum(exposure_of(row) for row in mine) + amount > authorization.max_usd + 1e-12:
            raise ValueError("authorization amount exceeded")
        if known is None:
            db.execute("insert into authorizations values(?,?,?,?)",
                       (authorization.authorization_id, run_id, terms, time.time()))

    def reserve(self, request_id: str, run_id: str, amount_usd: float, input_upper: int,
                output_upper: int, authorization: OneTimeAuthorization) -> bool:
        amount = _amount(amount_usd, "reservation")
        if not request_id or not run_id or any(type(v) is not int or v < 0 for v in (input_upper, output_upper)):
            raise ValueError("request/run identity and token upper bounds required")
        authorization.validate(run_id=run_id, amount=amount, price_version=self.price_version)
        with self._transaction() as db:
            prior = db.execute("select * from requests where request_id=?", (request_id,)).fetchone()
            if prior:
                if prior["run_id"] == run_id and prior["state"] == "done" and not prior["error"]:
                    return False
                raise ValueError("request identity is unresolved or non-idempotent")
            rows = list(db.execute("select * from requests"))
            exposure = sum(self._exposure(row) for row in rows)
            run_exposure = sum(self._exposure(row) for row in rows if row["run_id"] == run_id)
            used_input = sum(row["input_tokens"] if row["input_tokens"] is not None else row["reserve_input"] for row in rows)
            used_output = sum(row["output_tokens"] if row["output_tokens"] is not None else row["reserve_output"] for row in rows)
            if len(rows) + 1 > self.request_cap:
                raise ValueError("programme request cap reached")
            if exposure + amount > self.programme_cap_usd or run_exposure + amount > self.per_run_cap_usd:
                raise ValueError("cumulative USD cap reached")
            if used_input + input_upper > self.input_token_cap or used_output + output_upper > self.output_token_cap:
                raise ValueError("cumulative token cap reached")
            self._consume_authorization(db, authorization, run_id, amount, rows, self._exposure,
                                        lambda row: row["authorization_id"], lambda row: row["run_id"])
            db.execute("insert into requests values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (request_id, run_id, authorization.authorization_id, self.price_version, "reserved", 0,
                        amount, input_upper, output_upper, None, None, None, None, time.time(), None))
        return True

    def dispatched(self, request_id: str) -> None:
        with self._transaction() as db:
            changed = db.execute("update requests set state='dispatched',physical=1 "
                                 "where request_id=? and state='reserved' and physical=0", (request_id,)).rowcount
            if changed != 1:
                raise ValueError("dispatch requires one unused reservation")

    def settle(self, request_id: str, amount_usd: float, input_tokens: int, output_tokens: int) -> None:
        amount = _amount(amount_usd, "settlement")
        if any(type(v) is not int or v < 0 for v in (input_tokens, output_tokens)):
            raise ValueError("known nonnegative usage required")
        with self._transaction() as db:
            row = db.execute("select * from requests where request_id=?", (request_id,)).fetchone()
            if row is None or row["state"] != "dispatched" or not row["physical"]:
                raise ValueError("settlement requires one dispatched request")
            if amount > row["reserve_usd"] or input_tokens > row["reserve_input"] or output_tokens > row["reserve_output"]:
                raise ValueError("reservation premise violated")
            db.execute("update requests set state='done',settled_usd=?,input_tokens=?,output_tokens=?,settled_at=? "
                       "where request_id=?", (amount, input_tokens, output_tokens, time.time(), request_id))

    def mark_unknown(self, request_id: str, error: str) -> None:
        with self._transaction() as db:
            changed = db.execute("update requests set state='charged_unknown',error=?,settled_at=? "
                                 "where request_id=? and state='dispatched'", (error, time.time(), request_id)).rowcount
            if changed != 1:
                raise ValueError("unknown charge requires dispatched request")

    def snapshot(self) -> dict:
        connection = sqlite3.connect(f"file:{self.path.resolve()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            rows = list(connection.execute("select * from requests"))
        finally:
            connection.close()
        settled = sum(float(row["settled_usd"] or 0) for row in rows)
        reserved = sum(float(row["reserve_usd"]) for row in rows if row["settled_usd"] is None)
        return {"requests": len(rows), "physical_requests": sum(row["physical"] for row in rows),
                "settled_usd": settled, "reserved_or_unknown_usd": reserved,
                "exposure_usd": settled + reserved}


class ProgrammeBudgetLedger:
    """Anchor-bound adapter for the one real programme ledger.

    Construction and snapshots are read-only. Mutations require the explicit ``writes_enabled`` switch in
    addition to the gateway's paid flag and one-time authorization; remediation never enables it.
    """
    CANONICAL_PATH = Path(os.environ.get("JEVBAH_PROGRAMME_LEDGER", str(Path.home() / ".jev-bah-public" / "ledger" / "programme.sqlite")))

    def __init__(self, path: str | Path, *, expected_binding: str, programme_cap_usd: float,
                 input_token_cap: int, output_token_cap: int, request_cap: int, per_run_cap_usd: float,
                 price_version: str, input_price_per_million: float, output_price_per_million: float,
                 phase: str, writes_enabled: bool = False, research_round: str | None = None):
        supplied = Path(path)
        self.path = supplied.resolve()
        if supplied.is_symlink() or self.path != self.CANONICAL_PATH or not self.path.is_file():
            raise ValueError("canonical regular programme ledger required")
        self.expected_binding, self.price_version, self.phase = expected_binding, price_version, phase
        if not expected_binding or not price_version or not phase:
            raise ValueError("ledger binding, price version, and registered phase required")
        self.programme_cap_usd = usd(programme_cap_usd, "programme cap")
        self.per_run_cap_usd = usd(per_run_cap_usd, "per-run cap")
        self.input_price = usd(input_price_per_million, "input price")
        self.output_price = usd(output_price_per_million, "output price")
        self.input_only = price_version == INPUT_ONLY_PRICE_VERSION
        if self.input_only and (self.input_price != INPUT_PRICE or self.output_price != 0):
            raise ValueError("input-only billing profile has an unexpected price")
        #separate prospective paired-measurement protocols; old pilot limits remain unchanged
        research_counts = {"CALIBRATION_600": 600, "FINAL_1000": 1000, "FRESH_1000": 1000}
        ceiling = PILOT_BILLING_CEILING
        if research_round is not None:
            if research_round not in research_counts or phase != "CALIBRATED_SVOC_" + research_round:
                raise ValueError("unregistered research ledger phase")
            ceiling = Decimal(research_counts[research_round]) * INPUT_CONTEXT_CEILING * INPUT_PRICE / 1_000_000
        self._authorization_request_limit = research_counts[research_round] if research_round else PILOT_REQUEST_LIMIT
        self._authorization_dollar_limit = ceiling
        if self.input_only and not 0 < self.per_run_cap_usd <= ceiling:
            raise ValueError("R2 run budget outside the proposed pilot ceiling")
        if self.programme_cap_usd > 40 or any(type(value) is not int or value < 0
                                                for value in (input_token_cap, output_token_cap, request_cap)):
            raise ValueError("programme caps invalid")
        self.input_token_cap, self.output_token_cap, self.request_cap = input_token_cap, output_token_cap, request_cap
        self.writes_enabled = bool(writes_enabled)
        self._identity = (self.path.stat().st_dev, self.path.stat().st_ino)
        anchor_path = self.path.with_suffix(self.path.suffix + ".anchor.json")
        if anchor_path.is_symlink() or not anchor_path.is_file():
            raise ValueError("programme ledger anchor is not a regular file")
        anchor = json.loads(anchor_path.read_text())
        if (anchor.get("schema") != "jev-bah-program-budget-anchor-1"
                or anchor.get("program_id") != "jev-bah-programme-2026"
                or anchor.get("ledger_instance_id") != "jev-bah-programme-ledger-v1"
                or anchor.get("binding") != expected_binding
                or (anchor.get("sqlite_device"), anchor.get("sqlite_inode")) != self._identity):
            raise ValueError("programme ledger anchor identity mismatch")
        connection = self._connect(read_only=True)
        try:
            metadata = dict(connection.execute("select key,value from metadata"))
            from ..runtime.ledger_adapter import REQUIRED_COLUMNS
            columns = {row[1]: row[2] for row in connection.execute("pragma table_info(program_requests)")}
            if set(columns) != REQUIRED_COLUMNS or any(columns[key] != "TEXT" for key in ("reserve_usd", "usd")):
                raise ValueError("programme ledger columns or money storage mismatch")
        finally:
            connection.close()
        if (metadata.get("binding") != expected_binding
                or metadata.get("opening_spend_usd") != anchor.get("opening_spend_usd")):
            raise ValueError("programme ledger SQLite binding mismatch")
        self._opening = usd(metadata["opening_spend_usd"], "opening spend")

    def _assert_identity(self):
        if self.path.is_symlink() or (self.path.stat().st_dev, self.path.stat().st_ino) != self._identity:
            raise ValueError("programme ledger inode changed")

    def _connect(self, *, read_only: bool):
        self._assert_identity()
        if read_only:
            return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        if not self.writes_enabled:
            raise ValueError("programme ledger writes disabled")
        db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("begin immediate")
        except BaseException:
            db.close()
            raise
        return db

    def _cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return token_cost(input_tokens, output_tokens, self.input_price, self.output_price)

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens)):
            raise ValueError("nonnegative integer token counts required")
        return self._cost(input_tokens, output_tokens)

    def reserve(self, request_id: str, run_id: str, amount_usd: float, input_upper: int,
                output_upper: int, authorization: OneTimeAuthorization) -> bool:
        amount = usd(amount_usd, "reservation")
        if not request_id or not run_id or any(type(value) is not int or value < 0 for value in (input_upper, output_upper)):
            raise ValueError("token reservation bounds invalid")
        if self.input_only and (input_upper != INPUT_CONTEXT_CEILING or output_upper != 0):
            raise ValueError("input-only reservation requires the full enforced input ceiling")
        if self.input_only and (type(authorization.max_requests) is not int
                                or authorization.max_requests > self._authorization_request_limit
                                or usd(authorization.max_usd) > self._authorization_dollar_limit):
            raise ValueError("R2 authorization exceeds the proposed pilot ceiling")
        calculated = self._cost(input_upper, output_upper)
        if amount != calculated:
            raise ValueError("reservation does not match bound price version")
        authorization.validate(run_id=run_id, amount=amount, price_version=self.price_version)
        db = self._connect(read_only=False)
        try:
            old = db.execute("select * from program_requests where key=?", (request_id,)).fetchone()
            if old:
                if (old["run_binding"] == run_id and old["state"] == "done" and not old["error"]
                        and old["local_key"] == self._authorization_key(authorization)):
                    db.execute("commit"); return False
                raise ValueError("programme request unresolved or non-idempotent")
            rows = list(db.execute("select * from program_requests"))
            #the programme schema is frozen (no authorizations table). store a versioned, non-secret digest of
            #both the authorization identity and its immutable terms in local_key. rows sharing the identity
            #digest but not the complete key prove that a caller tried to alter the terms
            authorization_prefix = "v9auth:" + digest(authorization.authorization_id) + ":"
            authorization_key = self._authorization_key(authorization)
            mine = [row for row in rows if row["local_key"] == authorization.authorization_id
                    or str(row["local_key"]).startswith(authorization_prefix)]
            if any(row["run_binding"] != run_id for row in mine):
                raise ValueError("one-time authorization already bound to another run")
            if any(row["local_key"] != authorization_key for row in mine):
                raise ValueError("one-time authorization already bound to different terms")
            if len(mine) + 1 > authorization.max_requests:
                raise ValueError("one-time authorization already consumed")
            if self.input_only and any(
                row["run_binding"] == run_id and (row["local_key"] != authorization_key or row["state"] != "done")
                for row in rows
            ):
                raise ValueError("run already has an unresolved reservation or different authorization")
            with localcontext() as context:
                context.prec = 64
                exposures = {row["key"]: self._row_exposure(row) for row in rows}
                if sum(exposures[row["key"]] for row in mine) + amount > usd(authorization.max_usd):
                    raise ValueError("authorization amount exceeded")
                opening_row = db.execute("select value from metadata where key='opening_spend_usd'").fetchone()
                if opening_row is None or usd(opening_row[0]) != self._opening:
                    raise ValueError("opening spend no longer matches anchor")
                exposure = self._opening + sum(exposures.values()) + amount
                run_exposure = sum(exposures[row["key"]] for row in rows if row["run_binding"] == run_id) + amount
            used_input = sum(row["input_tokens"] if row["input_tokens"] is not None else row["reserve_input"] for row in rows)
            used_output = sum(row["output_tokens"] if row["output_tokens"] is not None else row["reserve_output"] for row in rows)
            if (len(rows) + 1 > self.request_cap or exposure > self.programme_cap_usd
                    or run_exposure > self.per_run_cap_usd or used_input + input_upper > self.input_token_cap
                    or (not self.input_only and used_output + output_upper > self.output_token_cap)):
                raise ValueError("cumulative programme budget exceeded")
            db.execute("""insert into program_requests
                (key,phase,run_binding,local_key,state,physical,reserve_input,reserve_output,reserve_usd,reserved_at)
                values(?,?,?,?,?,0,?,?,?,datetime('now'))""",
                       (request_id, self.phase, run_id, authorization_key, "reserved",
                        input_upper, output_upper, format(amount, "f")))
            db.execute("commit")
        except BaseException:
            if db.in_transaction:
                db.execute("rollback")
            raise
        finally:
            db.close()
        return True

    @staticmethod
    def _authorization_key(authorization):
        return "v9auth:" + digest(authorization.authorization_id) + ":" + digest(authorization.terms())

    @staticmethod
    def _row_exposure(row):
        billed, outstanding = row_money(row["state"], row["reserve_usd"], row["usd"], row["physical"])
        return billed + outstanding

    def settled_request(self, request_id: str, run_id: str, authorization: OneTimeAuthorization, usage) -> bool:
        db = self._connect(read_only=True)
        try:
            row = db.execute("select run_binding,local_key,state,physical,input_tokens,output_tokens,error,usd,reserve_usd "
                             "from program_requests where key=?", (request_id,)).fetchone()
        finally:
            db.close()
        return bool(row and row[:7] == (run_id, self._authorization_key(authorization), "done", 1, *usage, None)
                    and usd(row[7]) == self.cost(*usage) <= usd(row[8]))

    def dispatched(self, request_id: str) -> None:
        db = self._connect(read_only=False)
        try:
            changed = db.execute("update program_requests set physical=1 where key=? and state='reserved' and physical=0",
                                 (request_id,)).rowcount
            if changed != 1:
                raise ValueError("dispatch requires unique programme reservation")
            db.execute("commit")
        except BaseException:
            if db.in_transaction: db.execute("rollback")
            raise
        finally: db.close()

    def settle(self, request_id: str, amount_usd: float, input_tokens: int, output_tokens: int) -> None:
        amount = usd(amount_usd, "settlement")
        if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens)):
            raise ValueError("known usage required")
        if amount != self._cost(input_tokens, output_tokens):
            raise ValueError("settlement differs from bound prices")
        db = self._connect(read_only=False)
        try:
            row = db.execute("select * from program_requests where key=?", (request_id,)).fetchone()
            if row is None or row["state"] != "reserved" or not row["physical"]:
                raise ValueError("settlement requires one physical request")
            if (input_tokens > row["reserve_input"] or (not self.input_only and output_tokens > row["reserve_output"])
                    or amount > usd(row["reserve_usd"])):
                raise ValueError("token reservation premise violated")
            db.execute("update program_requests set state='done',input_tokens=?,output_tokens=?,usd=?,settled_at=datetime('now') where key=?",
                       (input_tokens, output_tokens, format(amount, "f"), request_id)); db.execute("commit")
        except BaseException:
            if db.in_transaction: db.execute("rollback")
            raise
        finally: db.close()

    def mark_unknown(self, request_id: str, error: str) -> None:
        db = self._connect(read_only=False)
        try:
            changed = db.execute("update program_requests set state='charged_unknown',usd=reserve_usd,error=?,settled_at=datetime('now') "
                                 "where key=? and state='reserved' and physical=1", (error, request_id)).rowcount
            if changed != 1: raise ValueError("unknown charge requires physical request")
            db.execute("commit")
        except BaseException:
            if db.in_transaction: db.execute("rollback")
            raise
        finally: db.close()


class BudgetGuard:
    """Compatibility admission view; accumulates admitted reservations in-process."""
    def __init__(self, programme_cap_usd: float, spent_usd: float, reserved_usd: float,
                 paid_api_allowed: bool = False):
        self.programme_cap_usd = _amount(programme_cap_usd, "programme cap")
        self.spent_usd = _amount(spent_usd, "spent")
        self.reserved_usd = _amount(reserved_usd, "reserved")
        self.paid_api_allowed = bool(paid_api_allowed)
        self._new_reservations = 0.0
        self._used_authorizations: set[str] = set()
        self._lock = threading.Lock()

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.programme_cap_usd - self.spent_usd - self.reserved_usd - self._new_reservations)

    def admit(self, worst_case_usd: float, *, authorization: OneTimeAuthorization | None = None,
              run_id: str = "", price_version: str = "") -> tuple[bool, str]:
        amount = _amount(worst_case_usd, "reservation")
        if not self.paid_api_allowed:
            return False, "PAID_API_ALLOWED=false"
        if authorization is None:
            return False, "ONE_TIME_AUTHORIZATION_REQUIRED"
        authorization.validate(run_id=run_id, amount=amount, price_version=price_version)
        with self._lock:
            if authorization.authorization_id in self._used_authorizations:
                return False, "ONE_TIME_AUTHORIZATION_ALREADY_CONSUMED"
            if amount > self.remaining_usd:
                return False, "GLOBAL_BUDGET_EXCEEDED"
            self._new_reservations += amount
            self._used_authorizations.add(authorization.authorization_id)
        return True, "ADMITTED"
