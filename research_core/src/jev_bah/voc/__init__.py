"""Selective Value-of-Computation research package (SVOC_EVAL_V1).

Offline / free only.  Nothing here constructs a provider, reads a credential or dispatches a request.  The deployable
controller is fail-closed: without an independent calibration artifact it always routes to RAG (H0).
"""
VERSION = "jev-bah-svoc-eval-1"
EVIDENCE_LEVELS = {
    "A": "HISTORICAL_LIVE_OBSERVATION",
    "B": "POST_HOC_REPLAY_OR_COUNTERFACTUAL_SIMULATION",
    "C": "INDEPENDENT_EVALUATION",
}
