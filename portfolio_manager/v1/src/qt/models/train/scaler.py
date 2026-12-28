"""Input standardization fit on the training rows only (D-068 Q9). Saved with the model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scaler:
        """Column mean/std of ``x`` (pass ONLY the fit rows). NaN/inf-aware; a constant or
        all-non-finite column gets std 1 so it maps to 0, not inf."""
        x = np.asarray(x, dtype=np.float64)
        x = np.where(np.isfinite(x), x, np.nan)
        if len(x):
            with np.errstate(invalid="ignore"):
                mean = np.nan_to_num(np.nanmean(x, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
                std = np.nanstd(x, axis=0)
        else:
            mean = np.zeros(x.shape[1], dtype=np.float64)
            std = np.ones(x.shape[1], dtype=np.float64)
        std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
        return cls(mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardized float32; NaN/±inf inputs become 0, the training mean."""
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        with np.errstate(over="ignore"):
            z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            np.savez(f, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> Scaler:
        with np.load(path) as z:
            return cls(z["mean"], z["std"])
