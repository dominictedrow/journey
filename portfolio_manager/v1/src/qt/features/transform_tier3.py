"""Phase 9c Tier 3 falsification transforms: Fibonacci vs. Placebo retracement levels.

Both transforms share ``_RetracementLevelTransform`` so the *only* difference between
``FibonacciLevelTransform`` and ``PlaceboLevelTransform`` is the retracement ratio set.
This guarantees an exact matched basis for scientific falsification.

Rows follow the long-form contract of :mod:`qt.features.transforms`:
``asof, asset_id, feature_name, feature_version, value``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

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

    def _iter_group_raw(
        self,
        rows: pd.DataFrame,
        *,
        window: int,
        ratios: tuple[float, ...],
        eps: float,
    ) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        """Stream strictly causal raw signed distances per ``(asset_id, feature_name)`` group."""
        if rows.empty:
            return

        ratio_arr = np.asarray(ratios, dtype=np.float64)
        n_ratios = len(ratios)
        values = pd.to_numeric(rows["value"], errors="coerce").to_numpy(dtype=np.float64)
        asof = rows["asof"].to_numpy()

        grouped = rows.groupby(["asset_id", "feature_name"], sort=False, dropna=False)
        for (_asset_id, feat_name), idx_labels in grouped.indices.items():
            positions = np.asarray(idx_labels, dtype=np.intp)
            order = np.argsort(asof[positions], kind="mergesort")
            sorted_pos = positions[order]
            x_sorted = values[sorted_pos]

            series = pd.Series(x_sorted, dtype=np.float64)
            roll_high = (
                series.rolling(window=window, min_periods=1).max().to_numpy(dtype=np.float64)
            )
            roll_low = (
                series.rolling(window=window, min_periods=1).min().to_numpy(dtype=np.float64)
            )
            rng = roll_high - roll_low

            finite_x = np.isfinite(x_sorted)
            valid_rng = finite_x & np.isfinite(rng) & (rng >= eps)
            flat_x = finite_x & ~valid_rng

            group_raw = np.full((len(x_sorted), n_ratios), np.nan, dtype=np.float64)
            if flat_x.any():
                group_raw[flat_x, :] = 0.0
            if valid_rng.any():
                base = (x_sorted[valid_rng] - roll_high[valid_rng]) / rng[valid_rng]
                group_raw[valid_rng, :] = base[:, None] + ratio_arr[None, :]

            yield str(feat_name), sorted_pos, group_raw

    @staticmethod
    def _standardize_group(
        group_raw: np.ndarray,
        feat_stats: RetracementStats | None,
        eps: float,
    ) -> np.ndarray:
        """Standardize one group's raw distance matrix (float64) into float32."""
        if feat_stats is None:
            # Safe fallback for unseen feature at apply time: keep dimensionless raw distance.
            return group_raw.astype(np.float32)

        n_ratios = group_raw.shape[1]
        out = np.full(group_raw.shape, np.nan, dtype=np.float64)
        for j in range(n_ratios):
            col = group_raw[:, j]
            finite = np.isfinite(col)
            if not finite.any():
                continue
            std_j = feat_stats.std[j]
            if std_j < eps:
                out[finite, j] = 0.0
            else:
                out[finite, j] = (col[finite] - feat_stats.mean[j]) / std_j
        return out.astype(np.float32)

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

        n_rows = len(rows)
        n_ratios = len(ratio_tuple)
        raw = np.full((n_rows, n_ratios), np.nan, dtype=np.float64)
        if n_rows == 0:
            return raw

        for _feat, sorted_pos, group_raw in self._iter_group_raw(
            rows, window=w, ratios=ratio_tuple, eps=tol
        ):
            raw[sorted_pos, :] = group_raw
        return raw

    def fit(self, train: pd.DataFrame) -> RetracementParams:
        """Fit per-(feature_name, ratio) mean and std strictly on ``train`` via streaming."""
        stats: dict[str, RetracementStats] = {}
        if len(train) == 0:
            return RetracementParams(
                window=self.window,
                ratios=self.ratios,
                eps=self.eps,
                stats=stats,
            )

        n_ratios = len(self.ratios)
        # Running (count, mean, M2) arrays of shape (n_ratios,) per feature via Chan's formula.
        accum: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for feat_name, _sorted_pos, group_raw in self._iter_group_raw(
            train, window=self.window, ratios=self.ratios, eps=self.eps
        ):
            state = accum.get(feat_name)
            if state is None:
                counts = np.zeros(n_ratios, dtype=np.int64)
                means = np.zeros(n_ratios, dtype=np.float64)
                m2s = np.zeros(n_ratios, dtype=np.float64)
                accum[feat_name] = (counts, means, m2s)
            else:
                counts, means, m2s = state

            for j in range(n_ratios):
                col = group_raw[:, j]
                finite = col[np.isfinite(col)]
                n_b = int(finite.size)
                if n_b == 0:
                    continue
                mean_b = float(np.mean(finite))
                m2_b = float(np.sum((finite - mean_b) ** 2))
                n_a = int(counts[j])
                if n_a == 0:
                    counts[j] = n_b
                    means[j] = mean_b
                    m2s[j] = m2_b
                else:
                    total = n_a + n_b
                    delta = mean_b - means[j]
                    means[j] = means[j] + delta * (n_b / total)
                    m2s[j] = m2s[j] + m2_b + (delta * delta) * (n_a * n_b / total)
                    counts[j] = total

        for feat_name, (counts, means, m2s) in accum.items():
            out_means: list[float] = []
            out_stds: list[float] = []
            for j in range(n_ratios):
                c = int(counts[j])
                if c == 0:
                    out_means.append(0.0)
                    out_stds.append(0.0)
                else:
                    out_means.append(float(means[j]))
                    out_stds.append(float(np.sqrt(max(m2s[j] / c, 0.0))))
            stats[feat_name] = RetracementStats(mean=tuple(out_means), std=tuple(out_stds))

        return RetracementParams(
            window=self.window,
            ratios=self.ratios,
            eps=self.eps,
            stats=stats,
        )

    def transform_matrix(self, rows: pd.DataFrame, params: RetracementParams) -> np.ndarray:
        """Return ``(len(rows), len(ratios))`` float32 standardized distance matrix."""
        n_rows = len(rows)
        n_ratios = len(params.ratios)
        if n_rows == 0:
            return np.empty((0, n_ratios), dtype=np.float32)

        out = np.full((n_rows, n_ratios), np.nan, dtype=np.float32)
        for feat_name, sorted_pos, group_raw in self._iter_group_raw(
            rows, window=params.window, ratios=params.ratios, eps=params.eps
        ):
            out[sorted_pos, :] = self._standardize_group(
                group_raw, params.stats.get(feat_name), params.eps
            )
        return out

    def apply(self, rows: pd.DataFrame, params: RetracementParams) -> pd.Series:
        """Return standardized distance to the nearest retracement level (or ``primary_ratio``)."""
        if len(rows) == 0:
            return pd.Series(np.empty(0, dtype=np.float32), index=rows.index, dtype=np.float32)

        out = np.full(len(rows), np.nan, dtype=np.float32)
        primary_idx = (
            params.ratios.index(self.primary_ratio) if self.primary_ratio is not None else None
        )

        for feat_name, sorted_pos, group_raw in self._iter_group_raw(
            rows, window=params.window, ratios=params.ratios, eps=params.eps
        ):
            group_std = self._standardize_group(
                group_raw, params.stats.get(feat_name), params.eps
            )
            if primary_idx is not None:
                out[sorted_pos] = group_std[:, primary_idx]
            else:
                valid = np.isfinite(group_raw).all(axis=1)
                if valid.any():
                    nearest_idx = np.argmin(np.abs(group_raw[valid]), axis=1)
                    out[sorted_pos[valid]] = group_std[valid, nearest_idx]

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

        n = len(rows)
        n_ratios = len(params.ratios)
        base_names = rows["feature_name"].astype(str)
        name_parts = [base_names + f"__{self._ratio_tag}_{ratio:.3f}" for ratio in params.ratios]

        data: dict[str, Any] = {}
        for col in rows.columns:
            if col == "feature_name":
                data[col] = pd.concat(name_parts, ignore_index=True)
            elif col == "feature_version":
                data[col] = np.full(n * n_ratios, version)
            elif col == "value":
                data[col] = mat.T.reshape(-1)
            else:
                data[col] = pd.concat([rows[col]] * n_ratios, ignore_index=True)
        return pd.DataFrame(data)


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
