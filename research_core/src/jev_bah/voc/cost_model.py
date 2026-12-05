"""Cost and latency attribution (units are explicit; nothing is apportioned or invented).

USD: settled cost of ONE physical Jev request under the R2 input-only price version
     (typesafe-jev-1.14.0-input-only-r2): input_tokens x 0.042 / 1e6.  Output tokens are recorded, not priced.
     These are internal ledger estimates, not a supplier invoice.
Shared RAG retrieval (local CPU, identical for every policy): NOT_PRICED; its wall time is shared and cancels in
     every policy difference, so it is reported separately and excluded from incremental utility.
Latency (s): per-arm wall seconds recorded by the R7 driver (end-to-end arm time incl. ledger/journal work) and the
     provider-side latency from the response trace (latency_ms / 1000) - reported separately, never mixed.
Expected cost/latency used by a controller at decision time = training-fold means (no per-task leakage).
"""
from __future__ import annotations

from decimal import Decimal

PRICE_VERSION = "typesafe-jev-1.14.0-input-only-r2"
USD_PER_MILLION_INPUT_TOKENS = Decimal("0.042")
RESERVATION_INPUT_TOKENS = 32768          #per-request reservation bound in the r2 ledger
SHARED_RAG_COST = "NOT_PRICED"


def request_usd(input_tokens: int) -> float:
    if type(input_tokens) is not int or input_tokens < 0:
        raise ValueError("input token count must be a nonnegative integer")
    return float(Decimal(input_tokens) * USD_PER_MILLION_INPUT_TOKENS / Decimal(1_000_000))


def reservation_usd(requests: int) -> float:
    return float(Decimal(requests * RESERVATION_INPUT_TOKENS) * USD_PER_MILLION_INPUT_TOKENS / Decimal(1_000_000))


def expected(values) -> float:
    values = list(values)
    if not values:
        raise ValueError("no training observations for the expectation")
    return sum(values) / len(values)
