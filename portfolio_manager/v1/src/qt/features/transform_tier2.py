"""Phase 9c Tier 2 data transforms: 2D imaging & time-frequency representations.

Each transform implements the ``Transform`` protocol (``name``, ``fit``, ``apply``) for scalar
feature-version runs via ``qt.features.transforms.run(...)`` AND exposes causal 2D/3D tensor
extractors (``transform_series``, ``transform_panel``) for downstream vision/CNN models.

All rolling windows are strictly causal ``[t - W + 1 .. t]`` sorted by ``asof`` within each
``(asset_id, feature_name)`` group. All learned parameters are fit strictly on ``train``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import signal

_WINDOW_CHUNK_SIZE = 4096


def _iter_sorted_groups(
    rows: pd.DataFrame,
) -> Iterator[tuple[Any, str, np.ndarray, np.ndarray]]:
    """Yield ``(asset_id, feature_name, pos_indices, values)`` sorted causally by ``asof``.

    ``pos_indices`` are 0-based positional indices into ``rows`` so callers can scatter results
    back into row-aligned arrays regardless of ``rows.index`` or input ordering.
    """
    if rows.empty:
        return
    work = pd.DataFrame(
        {
            "asset_id": rows["asset_id"].to_numpy(),
            "feature_name": rows["feature_name"].to_numpy(),
            "asof": rows["asof"].to_numpy(),
            "value": rows["value"].to_numpy(dtype=np.float64, copy=False),
            "_pos": np.arange(len(rows), dtype=np.intp),
        }
    )
    for (asset_id, feat), grp in work.groupby(
        ["asset_id", "feature_name"], sort=False, dropna=False
    ):
        order = np.argsort(grp["asof"].to_numpy(), kind="mergesort")
        pos = grp["_pos"].to_numpy()[order]
        vals = grp["value"].to_numpy(dtype=np.float64)[order]
        yield asset_id, str(feat), pos, vals


def _causal_windows(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(windows, valid_mask)`` for causal rolling windows of length ``window``.

    ``windows`` has shape ``(L - window + 1, window)`` where entry ``k`` corresponds to
    ``values[k : k + window]`` ending at index ``k + window - 1``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < window:
        return np.empty((0, window), dtype=np.float64), np.empty((0,), dtype=bool)
    windows = np.lib.stride_tricks.sliding_window_view(arr, window)
    valid = np.all(np.isfinite(windows), axis=1)
    return windows, valid


# ---------------------------------------------------------------------------
# 1. Gramian Angular Field (GASF / GADF)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GafParams:
    """Per-feature scaling bounds ``(vmin, vmax)`` fit strictly on training rows."""

    bounds: dict[str, tuple[float, float]]


class GafTransform:
    """Gramian Angular Summation Field (GASF) and/or Difference Field (GADF)."""

    name: str = "gaf"

    def __init__(
        self,
        window: int = 16,
        method: Literal["summation", "difference", "both"] = "summation",
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if method not in ("summation", "difference", "both"):
            raise ValueError(f"method must be 'summation', 'difference', or 'both', got {method!r}")
        self.window = window
        self.method: Literal["summation", "difference", "both"] = method

    @property
    def n_channels(self) -> int:
        return 2 if self.method == "both" else 1

    def fit(self, train: pd.DataFrame) -> GafParams:
        bounds: dict[str, tuple[float, float]] = {}
        if train.empty:
            return GafParams(bounds=bounds)
        for feat, grp in train.groupby("feature_name", sort=False, dropna=False):
            vals = grp["value"].to_numpy(dtype=np.float64, copy=False)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                bounds[str(feat)] = (0.0, 0.0)
            else:
                bounds[str(feat)] = (float(np.min(finite)), float(np.max(finite)))
        return GafParams(bounds=bounds)

    def transform_window(
        self,
        window_vals: np.ndarray,
        vmin: float,
        vmax: float,
    ) -> np.ndarray:
        """Compute GAF matrix for a single 1D window.

        Returns shape ``(W, W)`` for ``"summation"`` or ``"difference"``, or ``(2, W, W)`` for
        ``"both"``, dtype ``float32``.
        """
        w = np.asarray(window_vals, dtype=np.float64)
        n = w.size
        if w.ndim != 1 or n == 0 or not np.all(np.isfinite(w)):
            shape = (2, n, n) if self.method == "both" else (n, n)
            return np.zeros(shape, dtype=np.float32)

        if vmax > vmin:
            x_scaled = 2.0 * (w - vmin) / (vmax - vmin) - 1.0
            x_scaled = np.clip(x_scaled, -1.0, 1.0)
        else:
            x_scaled = np.zeros(n, dtype=np.float64)

        phi = np.arccos(x_scaled)
        if self.method == "summation":
            return np.cos(phi[:, None] + phi[None, :]).astype(np.float32)
        if self.method == "difference":
            return np.sin(phi[:, None] - phi[None, :]).astype(np.float32)
        gasf = np.cos(phi[:, None] + phi[None, :]).astype(np.float32)
        gadf = np.sin(phi[:, None] - phi[None, :]).astype(np.float32)
        return np.stack([gasf, gadf], axis=0)

    def transform_series(
        self,
        values: np.ndarray,
        vmin: float,
        vmax: float,
    ) -> np.ndarray:
        """Causal rolling GAF tensor of shape ``(L, C, W, W)`` float32 for one sorted series."""
        arr = np.asarray(values, dtype=np.float64)
        length = arr.size
        w_len = self.window
        out = np.zeros((length, self.n_channels, w_len, w_len), dtype=np.float32)
        windows, valid = _causal_windows(arr, w_len)
        if not np.any(valid):
            return out

        valid_idx = np.flatnonzero(valid)
        w_valid = windows[valid_idx]
        if vmax > vmin:
            x_scaled = 2.0 * (w_valid - vmin) / (vmax - vmin) - 1.0
            x_scaled = np.clip(x_scaled, -1.0, 1.0)
        else:
            x_scaled = np.zeros_like(w_valid, dtype=np.float64)

        phi = np.arccos(x_scaled)
        target_pos = valid_idx + (w_len - 1)
        if self.method == "summation":
            out[target_pos, 0] = np.cos(phi[:, :, None] + phi[:, None, :]).astype(np.float32)
        elif self.method == "difference":
            out[target_pos, 0] = np.sin(phi[:, :, None] - phi[:, None, :]).astype(np.float32)
        else:
            out[target_pos, 0] = np.cos(phi[:, :, None] + phi[:, None, :]).astype(np.float32)
            out[target_pos, 1] = np.sin(phi[:, :, None] - phi[:, None, :]).astype(np.float32)
        return out

    def transform_panel(self, rows: pd.DataFrame, params: GafParams) -> np.ndarray:
        """Causal rolling ``(N_rows, C, W, W)`` float32 tensor aligned to ``rows``."""
        n_rows = len(rows)
        out = np.zeros((n_rows, self.n_channels, self.window, self.window), dtype=np.float32)
        if n_rows == 0:
            return out
        for _, feat, pos, vals in _iter_sorted_groups(rows):
            if feat not in params.bounds:
                continue
            vmin, vmax = params.bounds[feat]
            out[pos] = self.transform_series(vals, vmin, vmax)
        return out

    def apply(self, rows: pd.DataFrame, params: GafParams) -> pd.Series:
        """Scalar summary per row: mean of upper-triangle GAF entries (0.0 for warmup/constant)."""
        n_rows = len(rows)
        if n_rows == 0:
            return pd.Series(dtype=np.float64, index=rows.index)

        out = np.zeros(n_rows, dtype=np.float64)
        w_len = self.window
        tri_k = 1 if w_len > 1 else 0
        tri_r, tri_c = np.triu_indices(w_len, k=tri_k)

        for _, feat, pos, vals in _iter_sorted_groups(rows):
            if feat not in params.bounds:
                continue
            vmin, vmax = params.bounds[feat]
            if vmax <= vmin:
                continue
            windows, valid = _causal_windows(vals, w_len)
            if not np.any(valid):
                continue
            valid_idx = np.flatnonzero(valid)
            scale = 2.0 / (vmax - vmin)
            for s in range(0, valid_idx.size, _WINDOW_CHUNK_SIZE):
                idx_chunk = valid_idx[s : s + _WINDOW_CHUNK_SIZE]
                w_chunk = windows[idx_chunk]
                x_scaled = np.clip((w_chunk - vmin) * scale - 1.0, -1.0, 1.0)
                phi = np.arccos(x_scaled)
                phi_r = phi[:, tri_r]
                phi_c = phi[:, tri_c]
                if self.method == "summation":
                    means = np.mean(
                        np.cos(phi_r + phi_c).astype(np.float32), axis=1, dtype=np.float64
                    )
                elif self.method == "difference":
                    means = np.mean(
                        np.sin(phi_r - phi_c).astype(np.float32), axis=1, dtype=np.float64
                    )
                else:
                    gasf_m = np.mean(
                        np.cos(phi_r + phi_c).astype(np.float32), axis=1, dtype=np.float64
                    )
                    gadf_m = np.mean(
                        np.sin(phi_r - phi_c).astype(np.float32), axis=1, dtype=np.float64
                    )
                    means = 0.5 * (gasf_m + gadf_m)
                out[pos[idx_chunk + (w_len - 1)]] = means
        return pd.Series(out, index=rows.index, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Markov Transition Field (MTF)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MtfFeatureParams:
    """Quantile bin cutpoints and row-normalized transition matrix for one feature."""

    edges: np.ndarray
    transition: np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MtfFeatureParams):
            return NotImplemented
        return bool(
            np.array_equal(self.edges, other.edges)
            and np.array_equal(self.transition, other.transition)
        )


@dataclass(frozen=True)
class MtfParams:
    """Per-feature MTF parameters fit strictly on training rows."""

    features: dict[str, MtfFeatureParams]


class MtfTransform:
    """Markov Transition Field over quantile-binned causal rolling windows."""

    name: str = "mtf"

    def __init__(self, window: int = 16, n_bins: int = 8) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {n_bins}")
        self.window = window
        self.n_bins = n_bins

    def _digitize(self, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(edges, values, side="right"), 0, self.n_bins - 1)

    def fit(self, train: pd.DataFrame) -> MtfParams:
        features: dict[str, MtfFeatureParams] = {}
        if train.empty:
            return MtfParams(features=features)

        q_probs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        edges_by_feat: dict[str, np.ndarray] = {}
        counts_by_feat: dict[str, np.ndarray] = {}

        for feat, grp in train.groupby("feature_name", sort=False, dropna=False):
            feat_str = str(feat)
            vals = grp["value"].to_numpy(dtype=np.float64, copy=False)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                edges_by_feat[feat_str] = np.zeros(self.n_bins - 1, dtype=np.float64)
            else:
                edges_by_feat[feat_str] = np.quantile(finite, q_probs).astype(np.float64)
            counts_by_feat[feat_str] = np.zeros((self.n_bins, self.n_bins), dtype=np.float64)

        for _, feat, _, vals in _iter_sorted_groups(train):
            if vals.size < 2 or feat not in edges_by_feat:
                continue
            finite_mask = np.isfinite(vals)
            pair_valid = finite_mask[:-1] & finite_mask[1:]
            if not np.any(pair_valid):
                continue
            bins = self._digitize(vals, edges_by_feat[feat])
            src = bins[:-1][pair_valid]
            dst = bins[1:][pair_valid]
            np.add.at(counts_by_feat[feat], (src, dst), 1.0)

        for feat_str, counts in counts_by_feat.items():
            row_sums = counts.sum(axis=1, keepdims=True)
            transition = np.divide(
                counts,
                row_sums,
                out=np.zeros_like(counts, dtype=np.float64),
                where=row_sums > 0.0,
            )
            features[feat_str] = MtfFeatureParams(
                edges=edges_by_feat[feat_str],
                transition=transition,
            )
        return MtfParams(features=features)

    def transform_series(
        self,
        values: np.ndarray,
        feat_params: MtfFeatureParams,
    ) -> np.ndarray:
        """Causal rolling MTF tensor of shape ``(L, W, W)`` float32 for one sorted series."""
        arr = np.asarray(values, dtype=np.float64)
        length = arr.size
        w_len = self.window
        out = np.zeros((length, w_len, w_len), dtype=np.float32)
        windows, valid = _causal_windows(arr, w_len)
        if not np.any(valid):
            return out

        valid_idx = np.flatnonzero(valid)
        q_idx = self._digitize(windows[valid_idx], feat_params.edges)
        mtf = feat_params.transition[q_idx[:, :, None], q_idx[:, None, :]]
        out[valid_idx + (w_len - 1)] = mtf.astype(np.float32)
        return out

    def transform_panel(self, rows: pd.DataFrame, params: MtfParams) -> np.ndarray:
        """Causal rolling ``(N_rows, W, W)`` float32 tensor aligned to ``rows``."""
        n_rows = len(rows)
        out = np.zeros((n_rows, self.window, self.window), dtype=np.float32)
        if n_rows == 0:
            return out
        for _, feat, pos, vals in _iter_sorted_groups(rows):
            feat_params = params.features.get(feat)
            if feat_params is None:
                continue
            out[pos] = self.transform_series(vals, feat_params)
        return out

    def apply(self, rows: pd.DataFrame, params: MtfParams) -> pd.Series:
        """Scalar summary per row: mean transition probability across the window."""
        n_rows = len(rows)
        if n_rows == 0:
            return pd.Series(dtype=np.float64, index=rows.index)
        out = np.zeros(n_rows, dtype=np.float64)
        w_len = self.window
        for _, feat, pos, vals in _iter_sorted_groups(rows):
            feat_params = params.features.get(feat)
            if feat_params is None:
                continue
            windows, valid = _causal_windows(vals, w_len)
            if not np.any(valid):
                continue
            valid_idx = np.flatnonzero(valid)
            for s in range(0, valid_idx.size, _WINDOW_CHUNK_SIZE):
                idx_chunk = valid_idx[s : s + _WINDOW_CHUNK_SIZE]
                q_idx = self._digitize(windows[idx_chunk], feat_params.edges)
                mtf = feat_params.transition[q_idx[:, :, None], q_idx[:, None, :]].astype(
                    np.float32
                )
                out[pos[idx_chunk + (w_len - 1)]] = np.mean(mtf, axis=(1, 2), dtype=np.float64)
        return pd.Series(out, index=rows.index, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Recurrence Plot
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecurrencePlotParams:
    """Per-feature distance thresholds ``eps`` fit strictly on training rows."""

    thresholds: dict[str, float]


class RecurrencePlotTransform:
    """Causal rolling pairwise distance recurrence plot (binary or soft exponential)."""

    name: str = "recurrence_plot"

    def __init__(
        self,
        window: int = 16,
        threshold_quantile: float = 0.2,
        soft: bool = False,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not (0.0 <= threshold_quantile <= 1.0):
            raise ValueError(f"threshold_quantile must be in [0, 1], got {threshold_quantile}")
        self.window = window
        self.threshold_quantile = threshold_quantile
        self.soft = soft

    def fit(self, train: pd.DataFrame) -> RecurrencePlotParams:
        thresholds: dict[str, float] = {}
        if train.empty:
            return RecurrencePlotParams(thresholds=thresholds)

        diffs_by_feat: dict[str, list[np.ndarray]] = {}
        fallback_by_feat: dict[str, list[np.ndarray]] = {}
        tri_r, tri_c = np.triu_indices(self.window, k=1)

        for _, feat, _, vals in _iter_sorted_groups(train):
            diffs_by_feat.setdefault(feat, [])
            fallback_by_feat.setdefault(feat, [])

            windows, valid = _causal_windows(vals, self.window)
            if np.any(valid) and tri_r.size > 0:
                w_valid = windows[valid]
                # Cap per-group windows deterministically to bound memory on large panels.
                if w_valid.shape[0] > 2000:
                    idx = np.linspace(0, w_valid.shape[0] - 1, 2000, dtype=np.intp)
                    w_valid = w_valid[idx]
                pair_diffs = np.abs(w_valid[:, tri_r] - w_valid[:, tri_c]).ravel()
                diffs_by_feat[feat].append(pair_diffs)
            else:
                finite = vals[np.isfinite(vals)]
                if finite.size >= 2:
                    fallback_by_feat[feat].append(np.abs(np.diff(finite)))

        for feat, chunks in diffs_by_feat.items():
            if chunks:
                all_diffs = np.concatenate(chunks)
                thresholds[feat] = float(np.quantile(all_diffs, self.threshold_quantile))
            elif fallback_by_feat[feat]:
                all_diffs = np.concatenate(fallback_by_feat[feat])
                thresholds[feat] = float(np.quantile(all_diffs, self.threshold_quantile))
            else:
                thresholds[feat] = 0.0

        return RecurrencePlotParams(thresholds=thresholds)

    def transform_series(self, values: np.ndarray, eps: float) -> np.ndarray:
        """Causal rolling recurrence plot tensor ``(L, W, W)`` float32 for one sorted series."""
        arr = np.asarray(values, dtype=np.float64)
        length = arr.size
        w_len = self.window
        out = np.zeros((length, w_len, w_len), dtype=np.float32)
        windows, valid = _causal_windows(arr, w_len)
        if not np.any(valid):
            return out

        valid_idx = np.flatnonzero(valid)
        w_valid = windows[valid_idx]
        dist = np.abs(w_valid[:, :, None] - w_valid[:, None, :])
        if self.soft:
            scale = max(float(eps), 1e-8)
            rec = np.exp(-dist / scale)
            rec = np.clip(rec, 1e-30, 1.0).astype(np.float32)
        else:
            rec = (dist <= float(eps)).astype(np.float32)
        out[valid_idx + (w_len - 1)] = rec
        return out

    def transform_panel(self, rows: pd.DataFrame, params: RecurrencePlotParams) -> np.ndarray:
        """Causal rolling ``(N_rows, W, W)`` float32 tensor aligned to ``rows``."""
        n_rows = len(rows)
        out = np.zeros((n_rows, self.window, self.window), dtype=np.float32)
        if n_rows == 0:
            return out
        for _, feat, pos, vals in _iter_sorted_groups(rows):
            if feat not in params.thresholds:
                continue
            out[pos] = self.transform_series(vals, params.thresholds[feat])
        return out

    def apply(self, rows: pd.DataFrame, params: RecurrencePlotParams) -> pd.Series:
        """Scalar summary per row: recurrence rate (mean of R matrix)."""
        n_rows = len(rows)
        if n_rows == 0:
            return pd.Series(dtype=np.float64, index=rows.index)
        out = np.zeros(n_rows, dtype=np.float64)
        w_len = self.window
        for _, feat, pos, vals in _iter_sorted_groups(rows):
            if feat not in params.thresholds:
                continue
            eps = float(params.thresholds[feat])
            windows, valid = _causal_windows(vals, w_len)
            if not np.any(valid):
                continue
            valid_idx = np.flatnonzero(valid)
            scale = max(eps, 1e-8)
            for s in range(0, valid_idx.size, _WINDOW_CHUNK_SIZE):
                idx_chunk = valid_idx[s : s + _WINDOW_CHUNK_SIZE]
                w_chunk = windows[idx_chunk]
                dist = np.abs(w_chunk[:, :, None] - w_chunk[:, None, :])
                if self.soft:
                    rec = np.clip(np.exp(-dist / scale), 1e-30, 1.0).astype(np.float32)
                else:
                    rec = (dist <= eps).astype(np.float32)
                out[pos[idx_chunk + (w_len - 1)]] = np.mean(rec, axis=(1, 2), dtype=np.float64)
        return pd.Series(out, index=rows.index, dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Spectrogram (STFT / Morlet CWT)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectrogramParams:
    """Per-feature log-magnitude ``(mean, std)`` fit strictly on training windows."""

    stats: dict[str, tuple[float, float]]


class SpectrogramTransform:
    """Causal rolling STFT or analytic Morlet wavelet spectrogram."""

    name: str = "spectrogram"

    def __init__(
        self,
        window: int = 32,
        nperseg: int = 8,
        noverlap: int = 4,
        mode: Literal["stft", "morlet"] = "stft",
        eps: float = 1e-8,
    ) -> None:
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        if nperseg < 2 or nperseg > window:
            raise ValueError(f"nperseg must be in [2, window={window}], got {nperseg}")
        if noverlap < 0 or noverlap >= nperseg:
            raise ValueError(f"noverlap must be in [0, nperseg={nperseg}), got {noverlap}")
        if mode not in ("stft", "morlet"):
            raise ValueError(f"mode must be 'stft' or 'morlet', got {mode!r}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.window = window
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.mode: Literal["stft", "morlet"] = mode
        self.eps = eps
        self._morlet_bank: np.ndarray | None = (
            self._build_morlet_filterbank() if mode == "morlet" else None
        )

    @property
    def n_freqs(self) -> int:
        return self.nperseg // 2 + 1

    @property
    def n_time_bins(self) -> int:
        if self.mode == "stft":
            step = self.nperseg - self.noverlap
            return (self.window - self.nperseg) // step + 1
        return self.window

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.n_freqs, self.n_time_bins)

    def _build_morlet_filterbank(self) -> np.ndarray:
        """Build frequency-domain analytic Morlet filterbank of shape ``(F, W)``."""
        w_len = self.window
        n_f = self.n_freqs
        center_freqs = np.linspace(1.0 / w_len, 0.5, n_f, dtype=np.float64)
        fft_freqs = np.fft.fftfreq(w_len)
        bank = np.zeros((n_f, w_len), dtype=np.float64)
        omega0 = 6.0
        for idx, fc in enumerate(center_freqs):
            sigma_f = max(fc / omega0, 1.0 / (2.0 * w_len))
            # Analytic wavelet: non-zero on positive frequencies only.
            pos = fft_freqs >= 0.0
            bank[idx, pos] = np.exp(-0.5 * ((fft_freqs[pos] - fc) / sigma_f) ** 2)
        return bank

    def _raw_log_mag(self, windows: np.ndarray) -> np.ndarray:
        """Compute ``log(|S| + eps)`` of shape ``(M, F, T_bins)`` for finite windows ``(M, W)``."""
        if self.mode == "stft":
            _, _, zxx = signal.stft(
                windows,
                nperseg=self.nperseg,
                noverlap=self.noverlap,
                boundary=None,
                padded=False,
                axis=-1,
            )
            mag = np.abs(zxx)
        else:
            assert self._morlet_bank is not None
            spec = np.fft.fft(windows, axis=-1)
            filtered = spec[:, None, :] * self._morlet_bank[None, :, :]
            cwt = np.fft.ifft(filtered, axis=-1)
            mag = np.abs(cwt)
        return np.log(mag + self.eps)

    def fit(self, train: pd.DataFrame) -> SpectrogramParams:
        stats: dict[str, tuple[float, float]] = {}
        if train.empty:
            return SpectrogramParams(stats=stats)

        # Exact running sufficient statistics (count, mean, M2) via Chan's parallel variance
        # algorithm so fit memory stays O(N_features) rather than O(N_rows * F * T_bins).
        accum: dict[str, tuple[int, float, float]] = {}
        for _, feat, _, vals in _iter_sorted_groups(train):
            accum.setdefault(feat, (0, 0.0, 0.0))
            windows, valid = _causal_windows(vals, self.window)
            if not np.any(valid):
                continue
            valid_idx = np.flatnonzero(valid)
            for s in range(0, valid_idx.size, _WINDOW_CHUNK_SIZE):
                idx_chunk = valid_idx[s : s + _WINDOW_CHUNK_SIZE]
                chunk = self._raw_log_mag(windows[idx_chunk]).ravel()
                n_b = int(chunk.size)
                if n_b == 0:
                    continue
                mean_b = float(np.mean(chunk))
                m2_b = float(np.sum((chunk - mean_b) ** 2))
                n_a, mean_a, m2_a = accum[feat]
                if n_a == 0:
                    accum[feat] = (n_b, mean_b, m2_b)
                else:
                    total = n_a + n_b
                    delta = mean_b - mean_a
                    new_mean = mean_a + delta * (n_b / total)
                    new_m2 = m2_a + m2_b + (delta * delta) * (n_a * n_b / total)
                    accum[feat] = (total, new_mean, new_m2)

        for feat, (count, mean, m2) in accum.items():
            if count == 0:
                stats[feat] = (0.0, 0.0)
            else:
                stats[feat] = (mean, float(np.sqrt(max(m2 / count, 0.0))))
        return SpectrogramParams(stats=stats)

    def transform_series(
        self,
        values: np.ndarray,
        mean: float,
        std: float,
    ) -> np.ndarray:
        """Causal rolling spectrogram ``(L, F, T_bins)`` float32 for one sorted series."""
        arr = np.asarray(values, dtype=np.float64)
        length = arr.size
        n_f, n_t = self.output_shape
        out = np.zeros((length, n_f, n_t), dtype=np.float32)
        if std < self.eps:
            return out
        windows, valid = _causal_windows(arr, self.window)
        if not np.any(valid):
            return out
        valid_idx = np.flatnonzero(valid)
        log_mag = self._raw_log_mag(windows[valid_idx])
        standardized = (log_mag - mean) / std
        out[valid_idx + (self.window - 1)] = standardized.astype(np.float32)
        return out

    def transform_panel(self, rows: pd.DataFrame, params: SpectrogramParams) -> np.ndarray:
        """Causal rolling ``(N_rows, F, T_bins)`` float32 tensor aligned to ``rows``."""
        n_rows = len(rows)
        n_f, n_t = self.output_shape
        out = np.zeros((n_rows, n_f, n_t), dtype=np.float32)
        if n_rows == 0:
            return out
        for _, feat, pos, vals in _iter_sorted_groups(rows):
            if feat not in params.stats:
                continue
            mean, std = params.stats[feat]
            out[pos] = self.transform_series(vals, mean, std)
        return out

    def apply(self, rows: pd.DataFrame, params: SpectrogramParams) -> pd.Series:
        """Scalar summary per row: mean standardized log-magnitude across ``(F, T_bins)``."""
        n_rows = len(rows)
        if n_rows == 0:
            return pd.Series(dtype=np.float64, index=rows.index)
        out = np.zeros(n_rows, dtype=np.float64)
        w_len = self.window
        for _, feat, pos, vals in _iter_sorted_groups(rows):
            if feat not in params.stats:
                continue
            mean, std = params.stats[feat]
            if std < self.eps:
                continue
            windows, valid = _causal_windows(vals, w_len)
            if not np.any(valid):
                continue
            valid_idx = np.flatnonzero(valid)
            for s in range(0, valid_idx.size, _WINDOW_CHUNK_SIZE):
                idx_chunk = valid_idx[s : s + _WINDOW_CHUNK_SIZE]
                log_mag = self._raw_log_mag(windows[idx_chunk])
                standardized = ((log_mag - mean) / std).astype(np.float32)
                out[pos[idx_chunk + (w_len - 1)]] = np.mean(
                    standardized, axis=(1, 2), dtype=np.float64
                )
        return pd.Series(out, index=rows.index, dtype=np.float64)
