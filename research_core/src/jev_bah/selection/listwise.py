"""Optional bounded comparison protocol; disabled from the default runtime."""
from __future__ import annotations

from dataclasses import dataclass

from ..provider.gateway import ProviderGateway


@dataclass(frozen=True)
class ComparisonLog:
    batch: tuple[str, ...]
    winner: str


class JevListwiseSelector:
    """Deterministic elimination over bounded batches; never treated as calibrated probabilities."""

    status = "OPTIONAL_ENGINEERING_PROTOCOL"

    def __init__(self, gateway: ProviderGateway, *, batch_size: int = 8, max_calls: int = 6):
        if batch_size < 2 or max_calls < 1:
            raise ValueError("invalid comparison limits")
        self.gateway, self.batch_size, self.max_calls = gateway, batch_size, max_calls

    def select_winner(self, query: str, options: dict[str, str]) -> tuple[str, list[ComparisonLog]]:
        if not options or len(options) > 20:
            raise ValueError("bounded options required")
        remaining, logs, calls = list(options), [], 0
        while len(remaining) > 1:
            next_round = []
            for begin in range(0, len(remaining), self.batch_size):
                batch = remaining[begin:begin + self.batch_size]
                if len(batch) == 1:
                    next_round.extend(batch)
                    continue
                if calls >= self.max_calls:
                    raise RuntimeError("LISTWISE_CALL_LIMIT")
                answer = self.gateway.choice(query=query, options={sid: options[sid] for sid in batch},
                                             context={"protocol": "bounded_elimination"}, model="jev-1.14.0")
                winner = answer["selected_choice"]
                if winner not in batch:
                    raise ValueError("invalid comparison winner")
                calls += 1
                logs.append(ComparisonLog(tuple(batch), winner))
                next_round.append(winner)
            remaining = next_round
        return remaining[0], logs

    def rank(self, query: str, options: dict[str, str]) -> tuple[list[str], list[ComparisonLog]]:
        """Compatibility name: returns only the evidenced winner, never a fabricated total order."""
        winner, logs = self.select_winner(query, options)
        return [winner], logs

