"""Training-row augmentation (D-068 Q12): stationary block bootstrap and mixup. Both are off by
default and switched on per model through an EXP (``augmentation:`` in configs/models.yaml).

Both act only on a fold's fit rows (the trainer passes nothing else). The bootstrap resamples
whole rows (features and label together, in time-contiguous blocks), so it never builds a new
price path and no label needs recomputing. No jitter, no time warping.
"""

from __future__ import annotations

import numpy as np


def stationary_bootstrap(n: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Politis–Romano stationary bootstrap: ``n`` positions in [0, n), blocks of geometric length
    with mean ``mean_block``, wrapping circularly."""
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    new_block = rng.random(n) < 1.0 / mean_block
    new_block[0] = True
    starts = rng.integers(0, n, size=n)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = starts[i] if new_block[i] else (out[i - 1] + 1) % n
    return out


def mixup_lambda(alpha: float, rng: np.random.Generator) -> float:
    return float(rng.beta(alpha, alpha))
