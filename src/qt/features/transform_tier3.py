"""Phase 9c Tier 3 falsification transforms: Fibonacci vs. Placebo retracement levels.

Both transforms share ``_RetracementLevelTransform`` so the *only* difference between
``FibonacciLevelTransform`` and ``PlaceboLevelTransform`` is the retracement ratio set.
This guarantees an exact matched basis for scientific falsification.

Rows follow the long-form contract of :mod:`qt.features.transforms`:
``asof, asset_id, feature_name, feature_version, value``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

FIBONACCI_RATIOS: tuple[float, ...] = (0.236, 0.382, 0.5, 0.618, 0.786)
PLACEBO_RATIOS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)


@dataclass(frozen=True)
class RetracementStats:
    """Per-feature train-fold mean and std for each retracement ratio."""

    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class RetracementParams:
    """Fitted parameters for a retracement-level transform."""

    window: int
    ratios: tuple[float, ...]
    eps: float
    stats: dict[str, RetracementStats]


@dataclass(frozen=True)
class _RetracementLevelTransform:
    """Shared strictly causal rolling-window retracement-level transform.

    For each ``(asset_id, feature_name)`` sorted strictly by ``asof``:

    - ``H_t = max(x[t - W + 1 .. t])`` (strictly causal, ``min_periods=1``)
    - ``L_t = min(x[t - W + 1 .. t])``
    - ``R_t = H_t - L_t``
    - ``level_r = H_t - r * R_t``
    - ``raw_dist_r = (x_t - level_r) / R_t = (x_t - H_t) / R_t + r``
      (or ``0.0`` when ``R_t < eps`` for finite ``x_t``, and ``NaN`` when ``x_t`` is non-finite)

    Per-``(feature_name, ratio)`` mean and std are fit strictly on the training fold.
    """

    name: ClassVar[str] = "retracement_levels"
    _ratio_tag: ClassVar[str] = "level"

    window: int = 20
    ratios: tuple[float, ...] = FIBONACCI_RATIOS
    eps: float = 1e-8
    primary_ratio: float | None = None

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")
        if not self.ratios:
            raise ValueError("ratios must be a non-empty tuple of floats")
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps}")
        if self.primary_ratio is not None and self.primary_ratio not in self.ratios:
            raise ValueError(
                f"primary_ratio {self.primary_ratio} is not in ratios {self.ratios}"
            )

    def compute_raw_distances(
        self,
        rows: pd.DataFrame,
        *,
        window: int | None = None,
        ratios: tuple[float, ...] | None = None,
        eps: float | None = None,
    ) -> np.ndarray:
        """Compute strictly causal raw signed distances, shape ``(len(rows), len(ratios))``."""
        w = self.window if window is None else window
        ratio_tuple = self.ratios if ratios is None else ratios
        tol = self.eps if eps is None else eps
        ratio_arr = np.asarray(ratio_tuple, dtype=np.float64)

        n_rows = len(rows)
        n_ratios = len(ratio_tuple)
        raw = np.full((n_rows, n_ratios), np.nan, dtype=np.float64)
        if n_rows == 0:
            return raw

        values = pd.to_numeric(rows["value"], errors="coerce").to_numpy(dtype=np.float64)
        asof = rows["asof"].to_numpy()

        grouped = rows.groupby(["asset_id", "feature_name"], sort=False, dropna=False)
        for idx_labels in grouped.indices.values():
            positions = np.asarray(idx_labels, dtype=np.intp)
            order = np.argsort(asof[positions], kind="mergesort")
            sorted_pos = positions[order]
            x_sorted = values[sorted_pos]

            series = pd.Series(x_sorted, dtype=np.float64)
            roll_high = series.rolling(window=w, min_periods=1).max().to_numpy(dtype=np.float64)
            roll_low = series.rolling(window=w, min_periods=1).min().to_numpy(dtype=np.float64)
            rng = roll_high - roll_low

            finite_x = np.isfinite(x_sorted)
            valid_rng = finite_x & np.isfinite(rng) & (rng >= tol)
            flat_x = finite_x & ~valid_rng

            group_raw = np.full((len(x_sorted), n_ratios), np.nan, dtype=np.float64)
            if flat_x.any():
                group_raw[flat_x, :] = 0.0
            if valid_rng.any():
                base = (x_sorted[valid_rng] - roll_high[valid_rng]) / rng[valid_rng]
                group_raw[valid_rng, :] = base[:, None] + ratio_arr[None, :]

            raw[sorted_pos, :] = group_raw

        return raw

    def fit(self, train: pd.DataFrame) -> RetracementParams:
        """Fit per-(feature_name, ratio) mean and std strictly on ``train``."""
        raw = self.compute_raw_distances(train)
        stats: dict[str, RetracementStats] = {}
        if len(train) == 0:
            return RetracementParams(
                window=self.window,
                ratios=self.ratios,
                eps=self.eps,
                stats=stats,
            )

        grouped = train.groupby("feature_name", sort=False, dropna=False)
        for feat_name, idx_labels in grouped.indices.items():
            positions = np.asarray(idx_labels, dtype=np.intp)
            feat_raw = raw[positions, :]
            means: list[float] = []
            stds: list[float] = []
            for j in range(len(self.ratios)):
                col = feat_raw[:, j]
                finite = col[np.isfinite(col)]
                if finite.size == 0:
                    means.append(0.0)
                    stds.append(0.0)
                else:
                    means.append(float(np.mean(finite)))
                    stds.append(float(np.std(finite, ddof=0)))
            stats[str(feat_name)] = RetracementStats(mean=tuple(means), std=tuple(stds))

        return RetracementParams(
            window=self.window,
            ratios=self.ratios,
            eps=self.eps,
            stats=stats,
        )

    def _compute_raw_and_standardized(
        self,
        rows: pd.DataFrame,
        params: RetracementParams,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute both raw (float64) and standardized (float32) distance matrices."""
        raw = self.compute_raw_distances(
            rows,
            window=params.window,
            ratios=params.ratios,
            eps=params.eps,
        )
        n_rows, n_ratios = raw.shape
        if n_rows == 0:
            return raw, np.empty((0, n_ratios), dtype=np.float32)

        standardized = np.full((n_rows, n_ratios), np.nan, dtype=np.float64)
        grouped = rows.groupby("feature_name", sort=False, dropna=False)
        for feat_name, idx_labels in grouped.indices.items():
            positions = np.asarray(idx_labels, dtype=np.intp)
            feat_raw = raw[positions, :]
            feat_stats = params.stats.get(str(feat_name))
            if feat_stats is None:
                # Safe fallback for unseen feature at apply time: keep dimensionless raw distance.
                standardized[positions, :] = feat_raw
                continue

            feat_std_out = np.full_like(feat_raw, np.nan)
            for j in range(n_ratios):
                col = feat_raw[:, j]
                finite = np.isfinite(col)
                if not finite.any():
                    continue
                std_j = feat_stats.std[j]
                if std_j < params.eps:
                    feat_std_out[finite, j] = 0.0
                else:
                    feat_std_out[finite, j] = (col[finite] - feat_stats.mean[j]) / std_j
            standardized[positions, :] = feat_std_out

        return raw, standardized.astype(np.float32)

    def transform_matrix(self, rows: pd.DataFrame, params: RetracementParams) -> np.ndarray:
        """Return ``(len(rows), len(ratios))`` float32 standardized distance matrix."""
        _, std_mat = self._compute_raw_and_standardized(rows, params)
        return std_mat

    def apply(self, rows: pd.DataFrame, params: RetracementParams) -> pd.Series:
        """Return standardized distance to the nearest retracement level (or ``primary_ratio``)."""
        if len(rows) == 0:
            return pd.Series(np.empty(0, dtype=np.float32), index=rows.index, dtype=np.float32)

        raw, std_mat = self._compute_raw_and_standardized(rows, params)
        if self.primary_ratio is not None:
            idx = params.ratios.index(self.primary_ratio)
            out = std_mat[:, idx]
        else:
            valid = np.isfinite(raw).all(axis=1)
            out = np.full(len(rows), np.nan, dtype=np.float32)
            if valid.any():
                nearest_idx = np.argmin(np.abs(raw[valid]), axis=1)
                out[valid] = std_mat[valid, nearest_idx]

        return pd.Series(out, index=rows.index, dtype=np.float32)

    def transform_frame(
        self,
        rows: pd.DataFrame,
        params: RetracementParams,
        version: int,
    ) -> pd.DataFrame:
        """Return expanded long-form DataFrame with one row per ``(input_row, ratio)``."""
        if not rows.empty and (rows["feature_version"] == version).any():
            raise ValueError(f"version {version} already exists in the input: pick a new version")

        mat = self.transform_matrix(rows, params)
        if rows.empty:
            out = rows.copy()
            out["feature_version"] = version
            return out

        parts: list[pd.DataFrame] = []
        for j, ratio in enumerate(params.ratios):
            part = rows.copy()
            part["feature_name"] = (
                part["feature_name"].astype(str) + f"__{self._ratio_tag}_{ratio:.3f}"
            )
            part["feature_version"] = version
            part["value"] = mat[:, j]
            parts.append(part)
        return pd.concat(parts, ignore_index=True)


@dataclass(frozen=True)
class FibonacciLevelTransform(_RetracementLevelTransform):
    """Tier 3 Fibonacci retracement-level transform."""

    name: ClassVar[str] = "fibonacci_levels"
    _ratio_tag: ClassVar[str] = "fib"

    window: int = 20
    ratios: tuple[float, ...] = FIBONACCI_RATIOS
    eps: float = 1e-8
    primary_ratio: float | None = None


@dataclass(frozen=True)
class PlaceboLevelTransform(_RetracementLevelTransform):
    """Tier 3 Placebo equally-spaced retracement-level transform (matched-basis control)."""

    name: ClassVar[str] = "placebo_levels"
    _ratio_tag: ClassVar[str] = "placebo"

    window: int = 20
    ratios: tuple[float, ...] = PLACEBO_RATIOS
    eps: float = 1e-8
    primary_ratio: float | None = None
