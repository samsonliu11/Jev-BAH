from __future__ import annotations

import numpy as np


def paired_bootstrap(a: list[float], b: list[float], *, samples: int = 2000, seed: int = 20261114,
                     families: list[str] | None = None) -> dict:
    if len(a) != len(b) or not a or samples < 1:
        raise ValueError("paired nonempty values required")
    delta = np.asarray(a, float) - np.asarray(b, float)
    if not np.all(np.isfinite(delta)):
        raise ValueError("finite paired values required")
    rng = np.random.default_rng(seed)
    if families is None:
        draws = delta[rng.integers(0, len(delta), size=(samples, len(delta)))].mean(axis=1)
        unit = "task"
    else:
        if len(families) != len(delta):
            raise ValueError("family alignment required")
        groups = {f: np.where(np.asarray(families) == f)[0] for f in set(families)}
        keys = sorted(groups)
        draws = []
        for _ in range(samples):
            sampled = rng.integers(0, len(keys), size=len(keys))
            indexes = np.concatenate([groups[keys[i]] for i in sampled])
            draws.append(delta[indexes].mean())
        draws = np.asarray(draws)
        unit = "family_cluster"
    return {"difference": float(delta.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "samples": samples, "seed": seed, "resampling_unit": unit}


def holm(p_values: list[float]) -> list[float]:
    if not p_values or any(type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1
                           for value in p_values):
        raise ValueError("finite p-values in [0,1] required")
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    out, maximum = [0.0] * len(p_values), 0.0
    for position, index in enumerate(order):
        maximum = max(maximum, min(1.0, (len(p_values) - position) * p_values[index]))
        out[index] = maximum
    return out

