"""Phase 9c Tier 1 data transforms.

All transforms implement the ``Transform`` protocol from ``qt.features.transforms``:
``fit(train)`` fits strictly on training rows and ``apply(rows, params)`` returns a
``pd.Series`` aligned to ``rows.index`` without mutating inputs or leaking future data.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats


def _iter_feature_positions(rows: pd.DataFrame) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(feature_name, integer_positions)`` preserving original row order."""
    if rows.empty:
        return
    names = rows["feature_name"].to_numpy()
    pos_series = pd.Series(np.arange(len(rows), dtype=np.intp))
    for feat, grp in pos_series.groupby(names, sort=False):
        yield str(feat), grp.to_numpy(dtype=np.intp)


def _causal_asof_lookup(
    ref_times: np.ndarray,
    ref_values: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    """Strictly causal backward lookup: for each ``t`` in ``query_times``, return the
    value from ``ref_values`` at the latest ``ref_time <= t`` (or ``NaN`` if none)."""
    if len(query_times) == 0:
        return np.empty((0,) + ref_values.shape[1:], dtype=float)
    if len(ref_times) == 0:
        return np.full((len(query_times),) + ref_values.shape[1:], np.nan, dtype=float)

    idx = np.searchsorted(ref_times, query_times, side="right") - 1
    out = np.full((len(query_times),) + ref_values.shape[1:], np.nan, dtype=float)
    valid = idx >= 0
    if np.any(valid):
        out[valid] = ref_values[idx[valid]]
    return out


def _asof_to_sortable(values: pd.Series | pd.Index | np.ndarray) -> np.ndarray:
    """Convert an ``asof`` sequence to a 1-D numpy array suitable for ``searchsorted``.

    Timezone-aware datetimes are normalized to UTC and stripped to tz-naive ``datetime64[ns]``
    so tz-aware and tz-naive timestamps compare cleanly without ``TypeError`` or object fallback.
    """
    if isinstance(values, (pd.Series, pd.Index)):
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            return (
                pd.DatetimeIndex(values)
                .tz_convert("UTC")
                .tz_localize(None)
                .to_numpy(dtype="datetime64[ns]")
            )
        if pd.api.types.is_datetime64_any_dtype(values.dtype):
            return pd.DatetimeIndex(values).to_numpy(dtype="datetime64[ns]")
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[ns]")
    if arr.dtype == object and len(arr) > 0 and isinstance(arr[0], pd.Timestamp):
        idx = pd.DatetimeIndex(arr)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        return idx.to_numpy(dtype="datetime64[ns]")
    return arr


# ---------------------------------------------------------------------------
# 1. QuantileRankGaussTransform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantileRankGaussParams:
    """Per-feature empirical CDF lookup tables fit strictly on training rows."""

    unique_values: dict[str, np.ndarray]
    mid_quantiles: dict[str, np.ndarray]
    eps: float


class QuantileRankGaussTransform:
    """Empirical CDF -> inverse-normal (RankGauss) transform fit per feature on train."""

    name: str = "quantile_rank_gauss"

    def __init__(self, eps: float = 1e-6) -> None:
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps}")
        self.eps = float(eps)

    def fit(self, train: pd.DataFrame) -> QuantileRankGaussParams:
        unique_values: dict[str, np.ndarray] = {}
        mid_quantiles: dict[str, np.ndarray] = {}
        if not train.empty:
            vals_all = train["value"].to_numpy(dtype=float)
            for feat, pos in _iter_feature_positions(train):
                vals = vals_all[pos]
                finite = vals[np.isfinite(vals)]
                if len(finite) == 0:
                    continue
                sorted_vals = np.sort(finite)
                uniq, idx, counts = np.unique(
                    sorted_vals, return_index=True, return_counts=True
                )
                mid_q = (idx + 0.5 * counts) / float(len(sorted_vals))
                unique_values[feat] = uniq
                mid_quantiles[feat] = mid_q
        return QuantileRankGaussParams(
            unique_values=unique_values,
            mid_quantiles=mid_quantiles,
            eps=self.eps,
        )

    def apply(self, rows: pd.DataFrame, params: QuantileRankGaussParams) -> pd.Series:
        out = np.full(len(rows), np.nan, dtype=float)
        if rows.empty:
            return pd.Series(out, index=rows.index, dtype=float)

        vals_all = rows["value"].to_numpy(dtype=float)
        eps = params.eps
        for feat, pos in _iter_feature_positions(rows):
            x = vals_all[pos]
            finite_mask = np.isfinite(x)
            if not np.any(finite_mask):
                continue
            uniq = params.unique_values.get(feat)
            if uniq is None or len(uniq) <= 1:
                out[pos[finite_mask]] = 0.0
                continue
            mid_q = params.mid_quantiles[feat]
            u = np.interp(x[finite_mask], uniq, mid_q, left=eps, right=1.0 - eps)
            u = np.clip(u, eps, 1.0 - eps)
            out[pos[finite_mask]] = stats.norm.ppf(u)

        return pd.Series(out, index=rows.index, dtype=float)


# ---------------------------------------------------------------------------
# 2. PeriodicEncodingTransform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodicEncodingParams:
    """Per-feature scaling parameters mapping values to ``u in [0, 1]``."""

    mode: Literal["quantile", "minmax"]
    eps: float
    quantile_x: dict[str, np.ndarray]
    quantile_u: dict[str, np.ndarray]
    minmax_bounds: dict[str, tuple[float, float]]


class PeriodicEncodingTransform:
    """Half-circle multi-frequency periodic encoding: ``sin(k * pi * u)``, ``cos(k * pi * u)``.

    Uses ``k * pi * u`` (half-circle) rather than ``2 * pi * u`` so that the 0th percentile
    (``u = 0``) and 100th percentile (``u = 1``) do not wrap to the same point.
    """

    name: str = "periodic_encoding"

    def __init__(
        self,
        n_freqs: int = 4,
        mode: Literal["quantile", "minmax"] = "quantile",
        eps: float = 1e-6,
        primary_k: int = 1,
        primary_fn: Literal["sin", "cos"] = "sin",
    ) -> None:
        if n_freqs < 1:
            raise ValueError(f"n_freqs must be >= 1, got {n_freqs}")
        if mode not in ("quantile", "minmax"):
            raise ValueError(f"mode must be 'quantile' or 'minmax', got {mode!r}")
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps}")
        if not (1 <= primary_k <= n_freqs):
            raise ValueError(f"primary_k must be in [1, {n_freqs}], got {primary_k}")
        if primary_fn not in ("sin", "cos"):
            raise ValueError(f"primary_fn must be 'sin' or 'cos', got {primary_fn!r}")

        self.n_freqs = int(n_freqs)
        self.mode: Literal["quantile", "minmax"] = mode
        self.eps = float(eps)
        self.primary_k = int(primary_k)
        self.primary_fn: Literal["sin", "cos"] = primary_fn

    def fit(self, train: pd.DataFrame) -> PeriodicEncodingParams:
        quantile_x: dict[str, np.ndarray] = {}
        quantile_u: dict[str, np.ndarray] = {}
        minmax_bounds: dict[str, tuple[float, float]] = {}

        if not train.empty:
            vals_all = train["value"].to_numpy(dtype=float)
            for feat, pos in _iter_feature_positions(train):
                vals = vals_all[pos]
                finite = vals[np.isfinite(vals)]
                if len(finite) == 0:
                    continue
                if self.mode == "quantile":
                    sorted_vals = np.sort(finite)
                    uniq, idx, counts = np.unique(
                        sorted_vals, return_index=True, return_counts=True
                    )
                    if len(uniq) == 1:
                        u_grid = np.array([0.0], dtype=float)
                    else:
                        mid_ranks = idx + 0.5 * (counts - 1.0)
                        u_grid = mid_ranks / float(len(sorted_vals) - 1)
                        u_grid[0] = 0.0
                        u_grid[-1] = 1.0
                    quantile_x[feat] = uniq
                    quantile_u[feat] = u_grid
                else:
                    minmax_bounds[feat] = (float(np.min(finite)), float(np.max(finite)))

        return PeriodicEncodingParams(
            mode=self.mode,
            eps=self.eps,
            quantile_x=quantile_x,
            quantile_u=quantile_u,
            minmax_bounds=minmax_bounds,
        )

    def _scale_to_unit(self, rows: pd.DataFrame, params: PeriodicEncodingParams) -> np.ndarray:
        u = np.full(len(rows), np.nan, dtype=float)
        if rows.empty:
            return u

        vals_all = rows["value"].to_numpy(dtype=float)
        for feat, pos in _iter_feature_positions(rows):
            x = vals_all[pos]
            finite_mask = np.isfinite(x)
            if not np.any(finite_mask):
                continue
            xf = x[finite_mask]
            if params.mode == "quantile":
                uniq = params.quantile_x.get(feat)
                if uniq is None or len(uniq) <= 1:
                    u[pos[finite_mask]] = 0.0
                else:
                    u_grid = params.quantile_u[feat]
                    u[pos[finite_mask]] = np.clip(
                        np.interp(xf, uniq, u_grid, left=0.0, right=1.0), 0.0, 1.0
                    )
            else:
                bounds = params.minmax_bounds.get(feat)
                if bounds is None or (bounds[1] - bounds[0]) < params.eps:
                    u[pos[finite_mask]] = 0.0
                else:
                    vmin, vmax = bounds
                    u[pos[finite_mask]] = np.clip((xf - vmin) / (vmax - vmin), 0.0, 1.0)
        return u

    def encode_array(self, u: np.ndarray) -> np.ndarray:
        """Encode ``u`` of shape ``(...)`` into half-circle features of shape ``(..., 2 * K)``.

        Channel order along the last axis is ``[sin(1*pi*u), cos(1*pi*u), ..., cos(K*pi*u)]``.
        """
        arr = np.asarray(u, dtype=float)
        clipped = np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), np.nan)
        freqs = np.arange(1, self.n_freqs + 1, dtype=float)
        angles = clipped[..., np.newaxis] * (np.pi * freqs)
        sins = np.sin(angles)
        coss = np.cos(angles)
        out = np.empty(arr.shape + (2 * self.n_freqs,), dtype=float)
        out[..., 0::2] = sins
        out[..., 1::2] = coss
        return out

    def apply(self, rows: pd.DataFrame, params: PeriodicEncodingParams) -> pd.Series:
        if rows.empty:
            return pd.Series(dtype=float, index=rows.index)
        u = self._scale_to_unit(rows, params)
        angle = (self.primary_k * np.pi) * u
        vals = np.sin(angle) if self.primary_fn == "sin" else np.cos(angle)
        return pd.Series(vals, index=rows.index, dtype=float)

    def transform_frame(
        self,
        rows: pd.DataFrame,
        params: PeriodicEncodingParams,
        version: int,
    ) -> pd.DataFrame:
        """Expand each row into ``2 * n_freqs`` long-form rows under ``feature_version=version``."""
        if (rows["feature_version"] == version).any():
            raise ValueError(f"version {version} already exists in the input: pick a new version")
        if rows.empty:
            empty = rows.copy()
            empty["feature_version"] = version
            return empty

        u = self._scale_to_unit(rows, params)
        u_clipped = np.where(np.isfinite(u), np.clip(u, 0.0, 1.0), np.nan)
        n = len(rows)
        n_channels = 2 * self.n_freqs
        values = np.empty(n * n_channels, dtype=float)
        base_names = rows["feature_name"].astype(str)
        name_parts: list[pd.Series] = []

        for k in range(1, self.n_freqs + 1):
            angle = u_clipped * (np.pi * k)
            ch_sin = 2 * (k - 1)
            values[ch_sin * n : (ch_sin + 1) * n] = np.sin(angle)
            values[(ch_sin + 1) * n : (ch_sin + 2) * n] = np.cos(angle)
            name_parts.append(base_names + f"__sin_k{k}")
            name_parts.append(base_names + f"__cos_k{k}")

        data: dict[str, Any] = {}
        for col in rows.columns:
            if col == "feature_name":
                data[col] = pd.concat(name_parts, ignore_index=True)
            elif col == "value":
                data[col] = values
            elif col == "feature_version":
                data[col] = np.full(n * n_channels, version)
            else:
                data[col] = pd.concat([rows[col]] * n_channels, ignore_index=True)
        return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# 3. MacroAnchorScaleTransform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacroAnchorScaleParams:
    """Per-feature median and IQR of anchored ratios fit strictly on training rows."""

    stats: dict[str, tuple[float, float]]
    eps: float


class MacroAnchorScaleTransform:
    """Scale features by a causal PIT macro anchor and standardize via train median/IQR."""

    name: str = "macro_anchor_scale"

    def __init__(
        self,
        anchor_series: pd.Series | None = None,
        anchor_col: str = "macro_anchor",
        anchor_feature_name: str | None = None,
        eps: float = 1e-8,
    ) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.anchor_series = anchor_series.copy() if anchor_series is not None else None
        self.anchor_col = anchor_col
        self.anchor_feature_name = anchor_feature_name
        self.eps = float(eps)

    def _resolve_anchors(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.empty(0, dtype=float)

        query_times = _asof_to_sortable(df["asof"])

        if self.anchor_series is not None:
            s = self.anchor_series.dropna()
            if s.empty:
                return np.full(len(df), np.nan, dtype=float)
            s_vals = s.to_numpy(dtype=float)
            finite = np.isfinite(s_vals)
            if not np.any(finite):
                return np.full(len(df), np.nan, dtype=float)
            ref_times = _asof_to_sortable(s.index[finite])
            ref_vals = s_vals[finite]
            order = np.argsort(ref_times, kind="mergesort")
            return _causal_asof_lookup(ref_times[order], ref_vals[order], query_times)

        if self.anchor_feature_name is not None:
            mask = df["feature_name"] == self.anchor_feature_name
            if not mask.any():
                return np.full(len(df), np.nan, dtype=float)
            sub = df.loc[mask, ["asof", "value"]].copy()
            sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
            sub = sub[np.isfinite(sub["value"].to_numpy(dtype=float))]
            if sub.empty:
                return np.full(len(df), np.nan, dtype=float)
            grouped = sub.groupby("asof", sort=True)["value"].mean()
            ref_times = _asof_to_sortable(grouped.index)
            ref_vals = grouped.to_numpy(dtype=float)
            return _causal_asof_lookup(ref_times, ref_vals, query_times)

        if self.anchor_col in df.columns:
            direct = pd.to_numeric(df[self.anchor_col], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(direct)
            if np.all(finite):
                return direct
            if not np.any(finite):
                return np.full(len(df), np.nan, dtype=float)
            sub = pd.DataFrame({"asof": df["asof"].to_numpy()[finite], "val": direct[finite]})
            grouped = sub.groupby("asof", sort=True)["val"].last()
            filled = _causal_asof_lookup(
                _asof_to_sortable(grouped.index),
                grouped.to_numpy(dtype=float),
                query_times,
            )
            return np.where(finite, direct, filled)

        return np.full(len(df), np.nan, dtype=float)

    def _anchored_ratios(self, df: pd.DataFrame) -> np.ndarray:
        vals = df["value"].to_numpy(dtype=float)
        anchors = self._resolve_anchors(df)
        valid = np.isfinite(vals) & np.isfinite(anchors) & (np.abs(anchors) >= self.eps)
        ratios = np.full(len(df), np.nan, dtype=float)
        if np.any(valid):
            ratios[valid] = vals[valid] / anchors[valid]
        return ratios

    def fit(self, train: pd.DataFrame) -> MacroAnchorScaleParams:
        stats_map: dict[str, tuple[float, float]] = {}
        if not train.empty:
            ratios = self._anchored_ratios(train)
            for feat, pos in _iter_feature_positions(train):
                r = ratios[pos]
                rf = r[np.isfinite(r)]
                if len(rf) == 0:
                    continue
                med = float(np.median(rf))
                q75, q25 = np.percentile(rf, [75.0, 25.0])
                iqr = float(q75 - q25)
                stats_map[feat] = (med, iqr)
        return MacroAnchorScaleParams(stats=stats_map, eps=self.eps)

    def apply(self, rows: pd.DataFrame, params: MacroAnchorScaleParams) -> pd.Series:
        out = np.full(len(rows), np.nan, dtype=float)
        if rows.empty:
            return pd.Series(out, index=rows.index, dtype=float)

        ratios = self._anchored_ratios(rows)
        for feat, pos in _iter_feature_positions(rows):
            r = ratios[pos]
            finite = np.isfinite(r)
            if not np.any(finite):
                continue
            stat = params.stats.get(feat)
            if stat is None:
                out[pos[finite]] = 0.0
                continue
            med, iqr = stat
            if iqr < params.eps:
                out[pos[finite]] = 0.0
            else:
                out[pos[finite]] = (r[finite] - med) / iqr

        return pd.Series(out, index=rows.index, dtype=float)


# ---------------------------------------------------------------------------
# 4. SoftRegimeNormTransform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SoftRegimeNormParams:
    """Per-feature, per-regime weighted means and stds fit strictly on training rows."""

    n_regimes: int
    means: dict[str, np.ndarray]
    stds: dict[str, np.ndarray]
    eps: float


class SoftRegimeNormTransform:
    """Soft per-regime z-score normalization weighted by filtered HMM regime probabilities."""

    name: str = "soft_regime_norm"

    def __init__(
        self,
        regime_cols: tuple[str, ...] | None = None,
        regime_probs: pd.DataFrame | None = None,
        prefix: str = "regime_prob_",
        eps: float = 1e-8,
    ) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.regime_cols = tuple(regime_cols) if regime_cols is not None else None
        self.regime_probs = regime_probs.copy() if regime_probs is not None else None
        self.prefix = prefix
        self.eps = float(eps)

    def _extract_weights(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        if self.regime_probs is not None:
            cols = (
                list(self.regime_cols)
                if self.regime_cols is not None
                else list(self.regime_probs.columns)
            )
            k = len(cols)
            if k == 0:
                return np.ones((n, 1), dtype=float)
            if n == 0:
                return np.empty((0, k), dtype=float)
            prob_df = self.regime_probs[cols].sort_index(kind="mergesort")
            ref_times = _asof_to_sortable(prob_df.index)
            ref_vals = prob_df.to_numpy(dtype=float)
            query_times = _asof_to_sortable(df["asof"])
            raw = _causal_asof_lookup(ref_times, ref_vals, query_times)
        else:
            if self.regime_cols is not None:
                cols = list(self.regime_cols)
            else:
                cols = [c for c in df.columns if isinstance(c, str) and c.startswith(self.prefix)]
            k = len(cols)
            if k == 0:
                return np.ones((n, 1), dtype=float)
            if n == 0:
                return np.empty((0, k), dtype=float)
            raw = df[cols].to_numpy(dtype=float)

        weights = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)
        row_sums = weights.sum(axis=1, keepdims=True)
        k_eff = weights.shape[1]
        positive = row_sums > 0.0
        normalized = np.full_like(weights, 1.0 / float(k_eff))
        np.divide(weights, row_sums, out=normalized, where=positive)
        return normalized

    def fit(self, train: pd.DataFrame) -> SoftRegimeNormParams:
        weights = self._extract_weights(train)
        n_regimes = weights.shape[1]
        means: dict[str, np.ndarray] = {}
        stds: dict[str, np.ndarray] = {}

        if not train.empty:
            vals_all = train["value"].to_numpy(dtype=float)
            for feat, pos in _iter_feature_positions(train):
                x = vals_all[pos]
                finite = np.isfinite(x)
                if not np.any(finite):
                    continue
                xf = x[finite]
                wf = weights[pos][finite]
                mu = np.zeros(n_regimes, dtype=float)
                sd = np.zeros(n_regimes, dtype=float)
                for k in range(n_regimes):
                    wk = wf[:, k]
                    w_sum = float(np.sum(wk))
                    if w_sum > self.eps:
                        m = float(np.sum(wk * xf) / w_sum)
                        v = float(np.sum(wk * (xf - m) ** 2) / w_sum)
                        mu[k] = m
                        sd[k] = float(np.sqrt(max(v, 0.0)))
                means[feat] = mu
                stds[feat] = sd

        return SoftRegimeNormParams(
            n_regimes=n_regimes,
            means=means,
            stds=stds,
            eps=self.eps,
        )

    def apply(self, rows: pd.DataFrame, params: SoftRegimeNormParams) -> pd.Series:
        out = np.full(len(rows), np.nan, dtype=float)
        if rows.empty:
            return pd.Series(out, index=rows.index, dtype=float)

        weights = self._extract_weights(rows)
        if weights.shape[1] != params.n_regimes:
            raise ValueError(
                f"regime count mismatch: fit saw {params.n_regimes}, apply saw {weights.shape[1]}"
            )

        vals_all = rows["value"].to_numpy(dtype=float)
        for feat, pos in _iter_feature_positions(rows):
            x = vals_all[pos]
            finite = np.isfinite(x)
            if not np.any(finite):
                continue
            mu = params.means.get(feat)
            if mu is None:
                out[pos[finite]] = 0.0
                continue
            sd = params.stds[feat]
            xf = x[finite]
            wf = weights[pos][finite]
            acc = np.zeros(len(xf), dtype=float)
            for k in range(params.n_regimes):
                if sd[k] >= params.eps:
                    acc += wf[:, k] * ((xf - mu[k]) / sd[k])
            out[pos[finite]] = acc

        return pd.Series(out, index=rows.index, dtype=float)


# ---------------------------------------------------------------------------
# 5. OhlcChartImageTransform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OhlcChartImageParams:
    """Volume scale caps fit strictly on training data for causal OHLCV chart rendering."""

    vol_cap_by_asset: dict[Any, float]
    global_vol_cap: float
    window: int
    height: int
    eps: float


def _render_ohlcv_window(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    window: int,
    height: int,
    vol_cap: float,
    eps: float,
) -> np.ndarray:
    """Render a causal window of length ``L <= window`` into a ``(3, height, window)`` float32
    tensor:
      - channel 0: high-low wick mask in ``[0, 1]``
      - channel 1: signed open-close body in ``[-1, 1]`` (``+1`` bull, ``-1`` bear, ``0`` doji)
      - channel 2: normalized volume bar height in ``[0, 1]``
    """
    img = np.zeros((3, height, window), dtype=np.float32)
    length = len(closes)
    if length == 0:
        return img

    prices = np.concatenate([opens, highs, lows, closes])
    finite_prices = prices[np.isfinite(prices)]
    if len(finite_prices) == 0:
        return img

    p_min = float(np.min(finite_prices))
    p_max = float(np.max(finite_prices))
    span = p_max - p_min
    mid_row = height // 2

    def _price_to_row(p: float) -> int:
        if span < eps:
            return mid_row
        r = int(np.round(((p_max - p) / span) * (height - 1)))
        return int(np.clip(r, 0, height - 1))

    col_offset = window - length
    for j in range(length):
        col = col_offset + j
        o = float(opens[j])
        h = float(highs[j])
        lo = float(lows[j])
        c = float(closes[j])
        if np.isfinite(o) and np.isfinite(h) and np.isfinite(lo) and np.isfinite(c):
            hi_val = max(h, o, c)
            lo_val = min(lo, o, c)
            r_hi = _price_to_row(hi_val)
            r_lo = _price_to_row(lo_val)
            img[0, r_hi : r_lo + 1, col] = 1.0

            r_top = _price_to_row(max(o, c))
            r_bot = _price_to_row(min(o, c))
            if c > o:
                img[1, r_top : r_bot + 1, col] = 1.0
            elif c < o:
                img[1, r_top : r_bot + 1, col] = -1.0

        v = float(volumes[j])
        if np.isfinite(v) and v > 0.0 and vol_cap > eps:
            v_norm = float(np.clip(v / vol_cap, 0.0, 1.0))
            bar_h = int(np.round(v_norm * (height - 1)))
            if v_norm > 0.0 and bar_h == 0:
                bar_h = 1
            img[2, height - bar_h : height, col] = np.float32(v_norm)

    return img


class OhlcChartImageTransform:
    """Causal rolling ``W``-bar OHLCV candle+volume tensor encoder ``(3, H, W)``."""

    name: str = "ohlc_chart_image"
    _OHLC_NAMES = frozenset({"open", "high", "low", "close"})

    def __init__(
        self,
        window: int = 20,
        height: int = 32,
        vol_quantile: float = 0.99,
        eps: float = 1e-8,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if height < 4:
            raise ValueError(f"height must be >= 4, got {height}")
        if not (0.0 < vol_quantile <= 1.0):
            raise ValueError(f"vol_quantile must be in (0, 1], got {vol_quantile}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")

        self.window = int(window)
        self.height = int(height)
        self.vol_quantile = float(vol_quantile)
        self.eps = float(eps)

    def _fit_vol_caps(
        self, asset_ids: np.ndarray, volumes: np.ndarray
    ) -> OhlcChartImageParams:
        vol_cap_by_asset: dict[Any, float] = {}
        finite_pos = volumes[np.isfinite(volumes) & (volumes > 0.0)]
        global_cap = (
            float(np.quantile(finite_pos, self.vol_quantile))
            if len(finite_pos) > 0
            else 1.0
        )
        if global_cap < self.eps:
            global_cap = 1.0

        if len(asset_ids) > 0:
            vol_series = pd.Series(volumes)
            for asset, grp in vol_series.groupby(asset_ids, sort=False):
                arr = grp.to_numpy(dtype=float)
                pos = arr[np.isfinite(arr) & (arr > 0.0)]
                if len(pos) > 0:
                    cap = float(np.quantile(pos, self.vol_quantile))
                    vol_cap_by_asset[asset] = cap if cap >= self.eps else global_cap

        return OhlcChartImageParams(
            vol_cap_by_asset=vol_cap_by_asset,
            global_vol_cap=global_cap,
            window=self.window,
            height=self.height,
            eps=self.eps,
        )

    def fit_ohlcv(self, train_ohlcv: pd.DataFrame) -> OhlcChartImageParams:
        """Fit per-asset and global volume caps strictly on wide ``train_ohlcv``."""
        if train_ohlcv.empty or "volume" not in train_ohlcv.columns:
            return OhlcChartImageParams(
                vol_cap_by_asset={},
                global_vol_cap=1.0,
                window=self.window,
                height=self.height,
                eps=self.eps,
            )
        return self._fit_vol_caps(
            train_ohlcv["asset_id"].to_numpy(),
            train_ohlcv["volume"].to_numpy(dtype=float),
        )

    def transform_ohlcv(
        self,
        ohlcv: pd.DataFrame,
        params: OhlcChartImageParams,
    ) -> dict[tuple[Any, Any], np.ndarray]:
        """Render causal ``(3, H, W)`` float32 tensors keyed by ``(asof, asset_id)``."""
        result: dict[tuple[Any, Any], np.ndarray] = {}
        if ohlcv.empty:
            return result

        has_vol = "volume" in ohlcv.columns
        for asset, grp in ohlcv.groupby("asset_id", sort=False):
            ordered = grp.sort_values("asof", kind="mergesort")
            asofs = ordered["asof"].to_numpy()
            opens = ordered["open"].to_numpy(dtype=float)
            highs = ordered["high"].to_numpy(dtype=float)
            lows = ordered["low"].to_numpy(dtype=float)
            closes = ordered["close"].to_numpy(dtype=float)
            volumes = (
                ordered["volume"].to_numpy(dtype=float)
                if has_vol
                else np.zeros(len(ordered), dtype=float)
            )
            vol_cap = params.vol_cap_by_asset.get(asset, params.global_vol_cap)

            for i in range(len(ordered)):
                start = max(0, i - params.window + 1)
                img = _render_ohlcv_window(
                    opens[start : i + 1],
                    highs[start : i + 1],
                    lows[start : i + 1],
                    closes[start : i + 1],
                    volumes[start : i + 1],
                    window=params.window,
                    height=params.height,
                    vol_cap=vol_cap,
                    eps=params.eps,
                )
                result[(asofs[i], asset)] = img
        return result

    def build_tensor(
        self,
        ohlcv: pd.DataFrame,
        params: OhlcChartImageParams,
    ) -> np.ndarray:
        """Render causal ``(N, 3, H, W)`` float32 tensor aligned to ``ohlcv`` row order."""
        if ohlcv.empty:
            return np.empty((0, 3, params.height, params.window), dtype=np.float32)

        out = np.zeros((len(ohlcv), 3, params.height, params.window), dtype=np.float32)
        has_vol = "volume" in ohlcv.columns
        opens_all = ohlcv["open"].to_numpy(dtype=float)
        highs_all = ohlcv["high"].to_numpy(dtype=float)
        lows_all = ohlcv["low"].to_numpy(dtype=float)
        closes_all = ohlcv["close"].to_numpy(dtype=float)
        volumes_all = (
            ohlcv["volume"].to_numpy(dtype=float)
            if has_vol
            else np.zeros(len(ohlcv), dtype=float)
        )
        asofs_all = _asof_to_sortable(ohlcv["asof"])
        pos_series = pd.Series(np.arange(len(ohlcv), dtype=np.intp))

        for asset, grp in pos_series.groupby(ohlcv["asset_id"].to_numpy(), sort=False):
            pos = grp.to_numpy(dtype=np.intp)
            order = np.argsort(asofs_all[pos], kind="mergesort")
            ordered_pos = pos[order]
            opens = opens_all[ordered_pos]
            highs = highs_all[ordered_pos]
            lows = lows_all[ordered_pos]
            closes = closes_all[ordered_pos]
            volumes = volumes_all[ordered_pos]
            vol_cap = params.vol_cap_by_asset.get(asset, params.global_vol_cap)

            for i in range(len(ordered_pos)):
                start = max(0, i - params.window + 1)
                out[ordered_pos[i]] = _render_ohlcv_window(
                    opens[start : i + 1],
                    highs[start : i + 1],
                    lows[start : i + 1],
                    closes[start : i + 1],
                    volumes[start : i + 1],
                    window=params.window,
                    height=params.height,
                    vol_cap=vol_cap,
                    eps=params.eps,
                )
        return out

    # -- Transform protocol (long-form rows) ---------------------------------

    def fit(self, train: pd.DataFrame) -> OhlcChartImageParams:
        if train.empty:
            return OhlcChartImageParams(
                vol_cap_by_asset={},
                global_vol_cap=1.0,
                window=self.window,
                height=self.height,
                eps=self.eps,
            )

        vol_rows = train[train["feature_name"] == "volume"]
        if not vol_rows.empty:
            return self._fit_vol_caps(
                vol_rows["asset_id"].to_numpy(),
                vol_rows["value"].to_numpy(dtype=float),
            )

        # Fallback for single/arbitrary feature long-form series: fit scale from |diff|.
        diff_assets: list[np.ndarray] = []
        diff_vals: list[np.ndarray] = []
        for (asset, _feat), grp in train.groupby(["asset_id", "feature_name"], sort=False):
            ordered = grp.sort_values("asof", kind="mergesort")
            vals = ordered["value"].to_numpy(dtype=float)
            if len(vals) >= 2:
                d = np.abs(np.diff(vals))
                pos_d = d[np.isfinite(d) & (d > 0.0)]
                if len(pos_d) > 0:
                    diff_vals.append(pos_d)
                    diff_assets.append(np.full(len(pos_d), asset, dtype=object))
        if not diff_vals:
            return self._fit_vol_caps(
                np.empty(0, dtype=object),
                np.empty(0, dtype=float),
            )
        return self._fit_vol_caps(
            np.concatenate(diff_assets),
            np.concatenate(diff_vals),
        )

    def _stream_ohlcv_body_means(
        self,
        ohlcv: pd.DataFrame,
        params: OhlcChartImageParams,
    ) -> dict[tuple[Any, Any], float]:
        """Stream per-asset OHLCV rendering and return only channel-1 body means."""
        summaries: dict[tuple[Any, Any], float] = {}
        if ohlcv.empty:
            return summaries

        has_vol = "volume" in ohlcv.columns
        for asset, grp in ohlcv.groupby("asset_id", sort=False):
            ordered = grp.sort_values("asof", kind="mergesort")
            asofs = ordered["asof"].to_numpy()
            opens = ordered["open"].to_numpy(dtype=float)
            highs = ordered["high"].to_numpy(dtype=float)
            lows = ordered["low"].to_numpy(dtype=float)
            closes = ordered["close"].to_numpy(dtype=float)
            volumes = (
                ordered["volume"].to_numpy(dtype=float)
                if has_vol
                else np.zeros(len(ordered), dtype=float)
            )
            vol_cap = params.vol_cap_by_asset.get(asset, params.global_vol_cap)

            for i in range(len(ordered)):
                start = max(0, i - params.window + 1)
                img = _render_ohlcv_window(
                    opens[start : i + 1],
                    highs[start : i + 1],
                    lows[start : i + 1],
                    closes[start : i + 1],
                    volumes[start : i + 1],
                    window=params.window,
                    height=params.height,
                    vol_cap=vol_cap,
                    eps=params.eps,
                )
                summaries[(asofs[i], asset)] = float(img[1].mean())
        return summaries

    def apply(self, rows: pd.DataFrame, params: OhlcChartImageParams) -> pd.Series:
        out = np.full(len(rows), np.nan, dtype=float)
        if rows.empty:
            return pd.Series(out, index=rows.index, dtype=float)

        present = set(rows["feature_name"].astype(str).unique())
        vals_all = rows["value"].to_numpy(dtype=float)

        if self._OHLC_NAMES.issubset(present):
            wide = (
                rows.groupby(["asof", "asset_id", "feature_name"], sort=False)["value"]
                .last()
                .unstack("feature_name")
                .reset_index()
            )
            for col in self._OHLC_NAMES:
                if col not in wide.columns:
                    wide[col] = np.nan
            summaries = self._stream_ohlcv_body_means(wide, params)
            del wide
            asofs = rows["asof"].to_numpy()
            assets = rows["asset_id"].to_numpy()
            for i in range(len(rows)):
                if np.isfinite(vals_all[i]):
                    out[i] = summaries.get((asofs[i], assets[i]), 0.0)
            return pd.Series(out, index=rows.index, dtype=float)

        # Single/arbitrary feature fallback: causal rolling synthetic OHLC image summary.
        pos_series = pd.Series(np.arange(len(rows), dtype=np.intp))
        for (asset, _feat), grp in pos_series.groupby(
            [rows["asset_id"].to_numpy(), rows["feature_name"].to_numpy()],
            sort=False,
        ):
            pos = grp.to_numpy(dtype=np.intp)
            sub_asof = _asof_to_sortable(rows["asof"].iloc[pos])
            order = np.argsort(sub_asof, kind="mergesort")
            ordered_pos = pos[order]
            closes = vals_all[ordered_pos]
            opens = np.empty_like(closes)
            opens[0] = closes[0]
            if len(closes) > 1:
                opens[1:] = closes[:-1]
            highs = np.fmax(opens, closes)
            lows = np.fmin(opens, closes)
            volumes = np.abs(closes - opens)
            vol_cap = params.vol_cap_by_asset.get(asset, params.global_vol_cap)

            for i in range(len(ordered_pos)):
                if not np.isfinite(closes[i]):
                    continue
                start = max(0, i - params.window + 1)
                img = _render_ohlcv_window(
                    opens[start : i + 1],
                    highs[start : i + 1],
                    lows[start : i + 1],
                    closes[start : i + 1],
                    volumes[start : i + 1],
                    window=params.window,
                    height=params.height,
                    vol_cap=vol_cap,
                    eps=params.eps,
                )
                out[ordered_pos[i]] = float(img[1].mean())

        return pd.Series(out, index=rows.index, dtype=float)
