"""Low-complexity outcome models for P(RAG correct | x) and P(Jev correct | x).

Pre-declared, NOT tuned on results: L2-regularised logistic regression (C = 1.0, lbfgs, max_iter 1000) on
standardised features (mean/sd from the TRAINING fold only).  Expected gain ΔQ(x) = P_J(x) - P_R(x).
Risk-aware variant: B = 200 bootstrap refits inside the training fold; the conservative gain is the 10th percentile.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

C_REGULARISATION = 1.0
BOOTSTRAP_REFITS = 200
LOWER_QUANTILE = 0.10


class ProbabilityModel:
    def __init__(self):
        self.mean = self.sd = self.model = self.constant = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ProbabilityModel":
        X, y = np.asarray(X, float), np.asarray(y, int)
        self.mean, self.sd = X.mean(axis=0), X.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        if len(set(y.tolist())) < 2:                       #degenerate fold: constant rate with a +1/+2 prior
            self.constant = (y.sum() + 1) / (len(y) + 2)
            return self
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = LogisticRegression(C=C_REGULARISATION, solver="lbfgs", max_iter=1000).fit(
                (X - self.mean) / self.sd, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        if self.constant is not None:
            return np.full(len(X), self.constant)
        return self.model.predict_proba((X - self.mean) / self.sd)[:, 1]


def gain_models(X, y_rag, y_jev):
    return ProbabilityModel().fit(X, y_rag), ProbabilityModel().fit(X, y_jev)


def bootstrap_gain_lower(X_train, y_rag, y_jev, X_test, *, seed: int, refits: int = BOOTSTRAP_REFITS,
                         quantile: float = LOWER_QUANTILE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(X_train)
    draws = np.empty((refits, len(X_test)))
    for b in range(refits):
        idx = rng.integers(0, n, n)
        rag, jev = gain_models(X_train[idx], y_rag[idx], y_jev[idx])
        draws[b] = jev.predict(X_test) - rag.predict(X_test)
    return np.quantile(draws, quantile, axis=0)
