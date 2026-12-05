"""Out-of-fold estimation and calibration diagnostics.

Calibration STATUS is a property of the data provenance, not of any score: an estimator is CALIBRATED only when it
was fit on an independent, preregistered calibration split (CALIBRATION_600) and frozen before evaluation.  Out-of-fold
estimates on PILOT_100 are EXPLORATORY_OOF_ON_EVALUATED_SET and never make the deployable controller calibrated.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from .outcome_model import bootstrap_gain_lower, gain_models

STATUS_DEPLOYABLE = "NOT_CALIBRATED"
STATUS_RESEARCH = "EXPLORATORY_OOF_ON_EVALUATED_SET"
INDEPENDENT_SPLIT = "CALIBRATION_600"
FOLDS = 10
PRIMARY_SEED = 20261123


def out_of_fold(X, y_rag, y_jev, c_jev, t_jev, *, seed: int = PRIMARY_SEED, folds: int = FOLDS,
                risk_aware: bool = True) -> dict:
    """Each task's estimates come from models fit on the OTHER folds only (tasks are the grouping unit)."""
    X, y_rag, y_jev = np.asarray(X, float), np.asarray(y_rag, int), np.asarray(y_jev, int)
    c_jev, t_jev = np.asarray(c_jev, float), np.asarray(t_jev, float)
    n = len(X)
    out = {k: np.full(n, np.nan) for k in ("p_rag", "p_jev", "gain", "gain_lower", "exp_cost", "exp_latency")}
    out["fold"] = np.full(n, -1)
    for k, (train, test) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        rag, jev = gain_models(X[train], y_rag[train], y_jev[train])
        out["p_rag"][test], out["p_jev"][test] = rag.predict(X[test]), jev.predict(X[test])
        out["gain"][test] = out["p_jev"][test] - out["p_rag"][test]
        if risk_aware:
            out["gain_lower"][test] = bootstrap_gain_lower(X[train], y_rag[train], y_jev[train], X[test],
                                                           seed=seed * 100 + k)
        out["exp_cost"][test] = c_jev[train].mean()
        out["exp_latency"][test] = t_jev[train].mean()
        out["fold"][test] = k
        if set(train) & set(test):
            raise AssertionError("fold leakage")
    return out


def ece(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(bins)
                     if (idx == b).any()) / len(p))


def reliability(pred, observed, *, bins: int = 5) -> list[dict]:
    """Quantile bins of the predicted value; mean predicted vs mean observed (+ count)."""
    pred, observed = np.asarray(pred, float), np.asarray(observed, float)
    order = np.argsort(pred, kind="stable")
    rows = []
    for b, chunk in enumerate(np.array_split(order, bins)):
        if len(chunk):
            rows.append({"bin": b, "n": int(len(chunk)), "mean_predicted": float(pred[chunk].mean()),
                         "mean_observed": float(observed[chunk].mean())})
    return rows


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))
