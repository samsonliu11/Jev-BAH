"""B5 oracle: the per-task best OBSERVED utility.  Uses outcomes by construction - an upper bound for offline
analysis only.  ``OracleOutcomes`` refuses to be read unless the caller declares the offline-bound purpose."""
from __future__ import annotations

from .controller import UtilityWeights, task_utility


class OracleOutcomes:
    def __init__(self, rows):
        self._rows = rows

    def routes(self, w: UtilityWeights, *, purpose: str) -> list[str]:
        if purpose != "OFFLINE_UPPER_BOUND_ONLY":
            raise PermissionError("ORACLE_OUTCOMES_ARE_NOT_A_DECISION_INPUT")
        out = []
        for r in self._rows:
            rag = task_utility(r["y_rag"], 0.0, r["t_rag"], w)
            jev = task_utility(r["y_jev"], r["c_jev"], r["t_jev"], w)
            out.append("JEV" if jev > rag else "RAG")          #ties -> rag (cheaper)
        return out
