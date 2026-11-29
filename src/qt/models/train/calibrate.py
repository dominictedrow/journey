"""Calibration on the held-out ``cal`` rows (D-068 Q17): temperature for the 3-class vote
models, isotonic for the meta learner's binary P(up)."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 100) -> float:
    """The T > 0 minimizing NLL of softmax(logits / T) on (logits, y class index)."""
    import torch

    z = torch.as_tensor(np.asarray(logits, dtype=np.float64))
    t = torch.as_tensor(np.asarray(y, dtype=np.int64))
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def apply_temperature(logits: np.ndarray, temp: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temp
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_isotonic(p: np.ndarray, y_up: np.ndarray) -> IsotonicRegression:
    """Isotonic P(up) from a raw score, same settings as the baseline's c (rules/baseline.py)."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True)
    return iso.fit(np.asarray(p, dtype=float), np.asarray(y_up, dtype=float))
