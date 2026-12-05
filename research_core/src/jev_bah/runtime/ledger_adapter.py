from __future__ import annotations

import json
import os
import sqlite3
import stat
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path

from ..controller.budget_guard import row_money, usd


@dataclass(frozen=True)
class LedgerSnapshot:
    requests: int
    physical_requests: int
    settled_exact: Decimal
    reserved_exact: Decimal
    opening_exact: Decimal
    binding: str
    anchor_verified: bool

    @property
    def settled_usd(self) -> float:
        return float(self.settled_exact)

    @property
    def reserved_usd(self) -> float:
        return float(self.reserved_exact)

    @property
    def opening_spend_usd(self) -> float:
        return float(self.opening_exact)

    @property
    def exposure_exact(self) -> Decimal:
        with localcontext() as context:
            context.prec = 64
            return self.opening_exact + self.settled_exact + self.reserved_exact

    @property
    def total_spend_usd(self) -> float:
        return self.opening_spend_usd + self.settled_usd

    @property
    def total_exposure_usd(self) -> float:
        return float(self.exposure_exact)


CANONICAL_LEDGER = Path(os.environ.get("JEVBAH_PROGRAMME_LEDGER", str(Path.home() / ".jev-bah-public" / "ledger" / "programme.sqlite")))
REQUIRED_COLUMNS = {"key", "phase", "run_binding", "local_key", "state", "physical", "reserve_input",
                    "reserve_output", "reserve_usd", "input_tokens", "output_tokens", "usd", "error",
                    "reserved_at", "settled_at"}


def read_programme_ledger(path: str | Path, *, allow_unanchored_test: bool = False) -> LedgerSnapshot:
    supplied = Path(path)
    if supplied.is_symlink():
        raise ValueError("PROGRAMME_LEDGER_SYMLINK_REFUSED")
    path = supplied.resolve()
    if not path.is_file():
        raise ValueError("PROGRAMME_LEDGER_MISSING")
    observed = path.stat()
    anchor_verified = False
    anchor = None
    if not allow_unanchored_test:
        if path != CANONICAL_LEDGER:
            raise ValueError("PROGRAMME_LEDGER_PATH_NOT_CANONICAL")
        anchor_path = path.with_suffix(path.suffix + ".anchor.json")
        anchor_stat = anchor_path.lstat()
        if anchor_path.is_symlink() or not stat.S_ISREG(anchor_stat.st_mode):
            raise ValueError("PROGRAMME_LEDGER_ANCHOR_UNSAFE")
        anchor = json.loads(anchor_path.read_text())
        if (anchor.get("schema") != "jev-bah-program-budget-anchor-1"
                or anchor.get("sqlite_device") != observed.st_dev
                or anchor.get("sqlite_inode") != observed.st_ino
                or anchor.get("program_id") != "jev-bah-programme-2026"
                or anchor.get("ledger_instance_id") != "jev-bah-programme-ledger-v1"):
            raise ValueError("PROGRAMME_LEDGER_ANCHOR_MISMATCH")
        anchor_verified = True
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("begin")
        tables = {row[0] for row in connection.execute("select name from sqlite_master where type='table'")}
        if tables != {"metadata", "program_requests"}:
            raise ValueError("PROGRAMME_LEDGER_SCHEMA_MISMATCH")
        columns = {row[1] for row in connection.execute("pragma table_info(program_requests)")}
        if columns != REQUIRED_COLUMNS:
            raise ValueError("PROGRAMME_LEDGER_COLUMNS_MISMATCH")
        metadata = dict(connection.execute("select key,value from metadata"))
        if not {"binding", "opening_spend_usd"} <= set(metadata):
            raise ValueError("PROGRAMME_LEDGER_METADATA_MISSING")
        if anchor_verified and (metadata["binding"] != anchor.get("binding")
                                or metadata["opening_spend_usd"] != anchor.get("opening_spend_usd")):
            raise ValueError("PROGRAMME_LEDGER_BINDING_MISMATCH")
        requests = physical = 0
        settled = reserved = Decimal(0)
        with localcontext() as context:
            context.prec = 64
            for state, reserve, charge, sent in connection.execute(
                    "select state,reserve_usd,usd,physical from program_requests"):
                billed, outstanding = row_money(state, reserve, charge, sent)
                requests += 1
                physical += sent
                settled += billed
                reserved += outstanding
        if path.is_symlink() or not os.path.samestat(observed, path.stat()):
            raise ValueError("PROGRAMME_LEDGER_INODE_CHANGED")
        return LedgerSnapshot(requests, physical, settled, reserved, usd(metadata["opening_spend_usd"]),
                              metadata["binding"], anchor_verified)
    finally:
        connection.close()

