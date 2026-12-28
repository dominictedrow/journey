"""Phase 9a CNN #1 vote model & streaming dataset (docs/components/09_vote_models.md §3.2; D-083).

Builds ``(B, 3, H, W)`` (combined market) or ``(B, 2, H, W)`` (per-market split,
``include_market_flag=False``) 2D numeric-feature tables over ``W = 64`` trading days:
- channel 0: LLM-adjusted numeric value (``NaN -> 0.0``)
- channel 1: finite validity mask (``1.0`` where finite, ``0.0`` where ``NaN``)
- channel 2 (optional, when ``include_market_flag=True``): constant market flag
  (``0.0`` for ``equity``, ``1.0`` for ``crypto``)

Architecture:
- 4 conv blocks (``channels = [32, 64, 128, 256]``): ``Conv -> spatial LayerNorm -> GELU -> Pool``
  with ``conv_dim == 2`` baseline or ``conv_dim == 1`` over-time fallback (EXP-005).
- Spatial Pyramid Pooling ``(1, 2, 4)`` baseline or global avg+max pooling ablation (EXP-013).
- Classifier head ``Linear(pooled, 256) -> activation -> Dropout -> Linear(256, 3)``.
"""

from __future__ import annotations

import contextlib
import gc
import math
import warnings
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch
from scipy.cluster.hierarchy import leaves_list, linkage
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qt.common.config import ModelSettings, ResourcesCfg, VoteCnn1Cfg
from qt.models.train.calibrate import fit_temperature
from qt.models.train.device import DevicePlan
from qt.models.train.resources import ResourceError, in_blackout
from qt.models.train.split import Inner
from qt.models.train.streaming import (
    FittedStreaming,
    StreamingDataset,
    StreamingScaler,
    _apply_scaler,
    _forward_model,
    _maybe_compile_streaming,
    _set_seed,
    _to_device,
)
from qt.models.votes.data import NEWS_META_COLS, VotePanel

VALID_MARKETS = frozenset({"equity", "crypto"})
NUM_CLASSES = 3
_MAX_EXACT_CORR_ROWS = 2048


def _base_row_specs(panel: VotePanel) -> list[tuple[str, str, int]]:
    """Return ``(family, feature_name, asset_idx)`` for every row in base concatenation order."""
    specs: list[tuple[str, str, int]] = []
    for a_idx in range(panel.n_assets):
        for fname in panel.asset_features:
            fam = panel.feature_families.get(fname, "unknown")
            specs.append((fam, fname, a_idx))
    for fname in panel.market_features:
        fam = panel.feature_families.get(fname, "unknown")
        specs.append((fam, fname, -1))
    for a_idx in range(panel.n_assets):
        for fname in NEWS_META_COLS:
            fam = panel.feature_families.get(fname, "news")
            specs.append((fam, fname, a_idx))
    return specs


def _family_row_order(panel: VotePanel) -> np.ndarray:
    """Sort rows by ``(family, feature_name, asset_idx)`` so same-family features are adjacent."""
    specs = _base_row_specs(panel)
    order = sorted(range(len(specs)), key=lambda i: specs[i])
    return np.asarray(order, dtype=np.int64)


def _extract_base_rows_for_days(panel: VotePanel, day_indices: np.ndarray) -> np.ndarray:
    """Extract ``(H, N)`` float32 base rows at the given ``day_indices``."""
    n_days = len(day_indices)
    blocks: list[np.ndarray] = []
    if panel.n_assets > 0 and panel.n_asset_features > 0:
        # (N, A, Fa) -> (A, Fa, N) -> (A * Fa, N)
        a_slice = np.asarray(panel.adj_asset[day_indices], dtype=np.float32)
        blocks.append(
            a_slice.transpose(1, 2, 0).reshape(panel.n_assets * panel.n_asset_features, n_days)
        )
    if panel.n_market_features > 0:
        # (N, Fm) -> (Fm, N)
        m_slice = np.asarray(panel.adj_market[day_indices], dtype=np.float32)
        blocks.append(m_slice.transpose(1, 0))
    if panel.n_assets > 0:
        # (N, A, 3) -> (A, 3, N) -> (A * 3, N)
        nm_slice = np.asarray(panel.news_meta[day_indices], dtype=np.float32)
        blocks.append(
            nm_slice.transpose(1, 2, 0).reshape(panel.n_assets * len(NEWS_META_COLS), n_days)
        )
    if not blocks:
        return np.empty((0, n_days), dtype=np.float32)
    return np.concatenate(blocks, axis=0)


def _normalize_rows_f32(rows: np.ndarray) -> np.ndarray:
    """NaN-safe row-wise centering and L2 normalization in float32."""
    valid = np.isfinite(rows)
    counts = valid.sum(axis=1)
    safe_sum = np.where(valid, rows, 0.0).sum(axis=1, dtype=np.float64)
    means = np.where(counts > 0, safe_sum / np.maximum(counts, 1), 0.0).astype(np.float32)
    centered = np.where(valid, rows - means[:, None], 0.0).astype(np.float32)
    norms = np.linalg.norm(centered, axis=1)
    nonzero = norms > 1e-6
    unit = np.zeros_like(centered)
    unit[nonzero] = centered[nonzero] / norms[nonzero, None]
    return unit


def _condensed_corr_distance(unit: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Compute condensed upper-triangle ``1 - corr`` distances in row chunks without ``(H, H)``."""
    n = unit.shape[0]
    condensed = np.empty(n * (n - 1) // 2, dtype=np.float64)
    pos = 0
    for i in range(0, n, chunk_size):
        i_end = min(i + chunk_size, n)
        block = unit[i:i_end] @ unit[i:].T
        for r in range(i_end - i):
            c_slice = block[r, r + 1 :]
            k = len(c_slice)
            if k > 0:
                d_slice = np.clip(1.0 - c_slice.astype(np.float64), 0.0, 2.0)
                condensed[pos : pos + k] = np.nan_to_num(d_slice, nan=1.0, posinf=2.0, neginf=0.0)
                pos += k
    return condensed


def _extract_feature_level_series(
    panel: VotePanel,
    days: np.ndarray,
    day_chunk: int = 256,
) -> np.ndarray:
    """Build ``(Fa + Fm + 3, len(days))`` float32 cross-asset mean series in bounded RAM."""
    n_days = len(days)
    n_fa = panel.n_asset_features
    n_fm = panel.n_market_features
    n_nm = len(NEWS_META_COLS) if panel.n_assets > 0 else 0
    f_tot = (n_fa if panel.n_assets > 0 else 0) + n_fm + n_nm
    out = np.full((f_tot, n_days), np.nan, dtype=np.float32)

    for start in range(0, n_days, day_chunk):
        end = min(start + day_chunk, n_days)
        d_idx = days[start:end]
        row_off = 0
        if panel.n_assets > 0 and n_fa > 0:
            a_blk = np.asarray(panel.adj_asset[d_idx], dtype=np.float32)  # (C, A, Fa)
            valid = np.isfinite(a_blk)
            cnt = valid.sum(axis=1)
            s = np.where(valid, a_blk, 0.0).sum(axis=1, dtype=np.float64)
            mean_f = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan).astype(np.float32)
            out[row_off : row_off + n_fa, start:end] = mean_f.T
            row_off += n_fa
        if n_fm > 0:
            m_blk = np.asarray(panel.adj_market[d_idx], dtype=np.float32)  # (C, Fm)
            out[row_off : row_off + n_fm, start:end] = m_blk.T
            row_off += n_fm
        if n_nm > 0:
            nm_blk = np.asarray(panel.news_meta[d_idx], dtype=np.float32)  # (C, A, 3)
            valid = np.isfinite(nm_blk)
            cnt = valid.sum(axis=1)
            s = np.where(valid, nm_blk, 0.0).sum(axis=1, dtype=np.float64)
            mean_nm = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan).astype(np.float32)
            out[row_off : row_off + n_nm, start:end] = mean_nm.T
    return out


def compute_correlation_row_order(
    panel: VotePanel,
    train_day_indices: Sequence[int] | np.ndarray,
    *,
    max_exact_rows: int = _MAX_EXACT_CORR_ROWS,
) -> np.ndarray:
    """Compute a train-fold-only hierarchical correlation clustering row permutation (EXP-005).

    Uses only ``train_day_indices`` so no validation/test data leaks into row ordering.
    For ``H <= max_exact_rows``, computes condensed upper-triangle distances in chunks without
    materializing an ``(H, H)`` matrix. For ``H > max_exact_rows``, clusters at the feature level
    (``Fa + Fm + 3``) and expands to asset rows so peak RAM stays well under the RAM cap.
    """
    days = np.asarray(train_day_indices, dtype=np.int64)
    if days.ndim != 1 or len(days) == 0:
        raise ValueError("train_day_indices must be a non-empty 1D sequence of day indices")
    if int(days.min()) < 0 or int(days.max()) >= panel.n_days:
        raise ValueError(
            f"train_day_indices out of bounds for panel with {panel.n_days} days: "
            f"[{int(days.min())}, {int(days.max())}]"
        )

    n_a = panel.n_assets
    n_fa = panel.n_asset_features
    n_fm = panel.n_market_features
    n_nm = len(NEWS_META_COLS)
    n_rows = n_a * n_fa + n_fm + n_a * n_nm
    if n_rows <= 2 or len(days) < 2:
        return np.arange(n_rows, dtype=np.int64)

    if n_rows <= max_exact_rows:
        rows = _extract_base_rows_for_days(panel, days)
        unit = _normalize_rows_f32(rows)
        condensed = _condensed_corr_distance(unit)
        tree = linkage(condensed, method="average")
        return np.asarray(leaves_list(tree), dtype=np.int64)

    # Large-H memory-safe path: cluster at feature level and expand to base rows.
    feat_series = _extract_feature_level_series(panel, days)
    f_tot = feat_series.shape[0]
    if f_tot <= 2:
        feat_order = np.arange(f_tot, dtype=np.int64)
    else:
        unit = _normalize_rows_f32(feat_series)
        condensed = _condensed_corr_distance(unit)
        tree = linkage(condensed, method="average")
        feat_order = np.asarray(leaves_list(tree), dtype=np.int64)

    n_af_group = n_fa if n_a > 0 else 0
    perm: list[int] = []
    for f_idx in feat_order:
        fi = int(f_idx)
        if fi < n_af_group:
            perm.extend(a * n_fa + fi for a in range(n_a))
        elif fi < n_af_group + n_fm:
            perm.append(n_a * n_fa + (fi - n_af_group))
        else:
            k = fi - n_af_group - n_fm
            perm.extend(n_a * n_fa + n_fm + a * n_nm + k for a in range(n_a))
    return np.asarray(perm, dtype=np.int64)


_CS_STATS = ("mean", "std", "p10", "p50", "p90")


def build_cross_section_table(
    panel: VotePanel,
    *,
    asset_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[str, str, int]]]:
    """Summarize each day's ``(A, Fa)`` panel into a compact ``(T, H_cs)`` cross-sectional table.

    Strictly per-day (zero cross-day lookahead; D-090):
    - For each asset feature ``f``: ``[nanmean, nanstd, p10, p50, p90]`` across selected assets.
    - All ``Fm`` market features verbatim.
    - Cross-sectional ``nanmean`` of the 3 ``news_meta`` columns across selected assets.
    Rows are ordered by ``(family, feature_name)``.
    """
    n_t = panel.n_days
    n_fa = panel.n_asset_features
    n_fm = panel.n_market_features
    n_nm = len(NEWS_META_COLS) if panel.n_assets > 0 else 0
    if asset_mask is not None:
        sel_mask = np.asarray(asset_mask, dtype=bool)
        if sel_mask.shape != (panel.n_assets,) or not np.any(sel_mask):
            sel_mask = np.ones(panel.n_assets, dtype=bool)
    else:
        sel_mask = np.ones(panel.n_assets, dtype=bool)

    specs: list[tuple[str, str, int]] = []
    cols: list[np.ndarray] = []

    if panel.n_assets > 0 and n_fa > 0:
        # Compute in chunks of 256 days so RAM stays tiny on full 10-year panels.
        cs_asset = np.full((n_t, n_fa * len(_CS_STATS)), np.nan, dtype=np.float32)
        for s0 in range(0, n_t, 256):
            s1 = min(n_t, s0 + 256)
            chunk = np.asarray(panel.adj_asset[s0:s1], dtype=np.float32)[:, sel_mask, :]
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                c_mean = np.nanmean(chunk, axis=1)
                c_std = np.nanstd(chunk, axis=1)
                q = np.nanpercentile(chunk, [10.0, 50.0, 90.0], axis=1)  # (3, dt, Fa)
            # Stack per feature: (dt, Fa, 5) -> (dt, Fa * 5)
            stacked = np.stack([c_mean, c_std, q[0], q[1], q[2]], axis=-1)
            cs_asset[s0:s1] = stacked.reshape(s1 - s0, n_fa * len(_CS_STATS))
        cols.append(cs_asset)
        for fname in panel.asset_features:
            fam = panel.feature_families.get(fname, "other")
            for st in _CS_STATS:
                specs.append((fam, f"{fname}__{st}", -1))

    if n_fm > 0:
        cols.append(np.asarray(panel.adj_market, dtype=np.float32))
        for fname in panel.market_features:
            specs.append((panel.feature_families.get(fname, "market"), fname, -1))

    if n_nm > 0:
        cs_nm = np.zeros((n_t, n_nm), dtype=np.float32)
        for s0 in range(0, n_t, 256):
            s1 = min(n_t, s0 + 256)
            chunk = np.asarray(panel.news_meta[s0:s1], dtype=np.float32)[:, sel_mask, :]
            with np.errstate(all="ignore"):
                cs_nm[s0:s1] = np.nan_to_num(np.nanmean(chunk, axis=1), nan=0.0)
        cols.append(cs_nm)
        for col in NEWS_META_COLS:
            specs.append(("news", col, -1))

    if not cols:
        return np.empty((n_t, 0), dtype=np.float32), []

    mat = np.concatenate(cols, axis=1)
    order = sorted(range(len(specs)), key=lambda i: (specs[i][0], specs[i][1]))
    perm = np.asarray(order, dtype=np.int64)
    return mat[:, perm], [specs[int(i)] for i in perm]


def build_market_cross_section_tables(
    panel: VotePanel,
) -> dict[str, tuple[np.ndarray, list[tuple[str, str, int]]]]:
    """Build separate equity-only and crypto-only cross-section tables (sharing when identical)."""
    eq_mask = panel.market_asset_mask("equity")
    cr_mask = panel.market_asset_mask("crypto")
    eq_tbl = build_cross_section_table(panel, asset_mask=eq_mask)
    if np.array_equal(eq_mask, cr_mask):
        return {"equity": eq_tbl, "crypto": eq_tbl}
    cr_tbl = build_cross_section_table(panel, asset_mask=cr_mask)
    return {"equity": eq_tbl, "crypto": cr_tbl}


def active_market_row_indices(
    table: np.ndarray,
    day_indices: Sequence[int] | np.ndarray,
    *,
    specs: Sequence[tuple[str, str, int]] | None = None,
    drop_families: Sequence[str] = (),
) -> np.ndarray:
    """Return column indices of ``table`` ``(T, H)`` with any finite value in ``day_indices``.

    Computed strictly on fit/train day indices to avoid any validation/test leakage when dropping
    all-NaN rows for a single-market model. When ``drop_families`` is provided alongside
    ``specs``, columns whose ``specs[i][0]`` (family name) is in ``drop_families`` are also
    dropped.
    """
    arr = np.asarray(table)
    if arr.ndim != 2:
        raise ValueError(f"table must be 2D (T, H), got shape {arr.shape}")
    days = np.asarray(day_indices, dtype=np.int64)
    if days.ndim != 1 or len(days) == 0:
        raise ValueError("day_indices must be a non-empty 1D sequence of day indices")
    if int(days.min()) < 0 or int(days.max()) >= arr.shape[0]:
        raise ValueError(
            f"day_indices out of bounds for table with {arr.shape[0]} days: "
            f"[{int(days.min())}, {int(days.max())}]"
        )
    if specs is not None and len(specs) != arr.shape[1]:
        raise ValueError(
            f"specs length ({len(specs)}) must match table columns ({arr.shape[1]})"
        )
    drop_set = frozenset(drop_families)
    if drop_set and specs is None:
        raise ValueError("specs must be provided when drop_families is non-empty")
    if arr.shape[1] == 0:
        return np.empty(0, dtype=np.int64)
    keep = np.any(np.isfinite(arr[days]), axis=0)
    if drop_set and specs is not None:
        fam_ok = np.asarray([spec[0] not in drop_set for spec in specs], dtype=bool)
        keep = keep & fam_ok
    return np.flatnonzero(keep).astype(np.int64)


def filter_active_market_rows(
    table: np.ndarray,
    specs: Sequence[tuple[str, str, int]],
    day_indices: Sequence[int] | np.ndarray,
    drop_families: Sequence[str] = (),
) -> np.ndarray:
    """Drop rows in ``drop_families`` and rows with zero finite values on ``day_indices``."""
    return active_market_row_indices(
        table,
        day_indices,
        specs=specs,
        drop_families=drop_families,
    )


def _extract_batch_numeric(batch: Any) -> np.ndarray:
    if isinstance(batch, torch.Tensor):
        return batch.detach().cpu().numpy()
    if isinstance(batch, dict) and "x" in batch:
        val = batch["x"]
        return val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
    raise TypeError(f"cannot extract numeric tensor from batch type {type(batch).__name__}")


def fit_cnn1_scaler(
    dataset: StreamingDataset,
    fit_indices: np.ndarray,
    batch_size: int,
    scaler_mode: str = "pixel",
) -> StreamingScaler:
    """Fit a CNN #1 ``StreamingScaler`` strictly on ``fit_indices``.

    - ``"pixel"``: per-pixel ``(C, H, W)`` stats via ``StreamingScaler.fit_batches``.
    - ``"per_row"``: per-feature ``(C, H, 1)`` stats (``(1, H, 1)`` for dict batches) pooled
      across all ``(batch, W)`` finite entries, broadcasting cleanly over ``(B, C, H, W)``.
    """
    if scaler_mode == "pixel":
        return StreamingScaler.fit_batches(dataset, fit_indices, batch_size)
    if scaler_mode != "per_row":
        raise ValueError(
            f"unsupported scaler_mode {scaler_mode!r}; expected 'pixel' or 'per_row'"
        )
    if len(fit_indices) == 0:
        raise ValueError("fit_indices must be non-empty")

    count: np.ndarray | None = None
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None

    for start in range(0, len(fit_indices), batch_size):
        idx = fit_indices[start : start + batch_size]
        arr = np.asarray(_extract_batch_numeric(dataset.get_batch(idx)), dtype=np.float64)
        if arr.ndim != 4:
            raise ValueError(
                f"per_row scaler expects 4D batch (B, C, H, W), got shape {arr.shape}"
            )
        valid = np.isfinite(arr)
        if count is None:
            shape = (arr.shape[1], arr.shape[2])
            count = np.zeros(shape, dtype=np.float64)
            mean = np.zeros(shape, dtype=np.float64)
            m2 = np.zeros(shape, dtype=np.float64)
        n_b = valid.sum(axis=(0, 3))
        has = n_b > 0
        if not np.any(has):
            continue
        safe = np.where(valid, arr, 0.0)
        mean_b = np.zeros_like(mean)
        mean_b[has] = safe.sum(axis=(0, 3))[has] / n_b[has]
        diff = np.where(valid, arr - mean_b[None, :, :, None], 0.0)
        m2_b = (diff * diff).sum(axis=(0, 3))

        n_tot = count + n_b
        delta = mean_b - mean
        upd = n_tot > 0
        mean_new = mean.copy()
        mean_new[upd] = mean[upd] + delta[upd] * (n_b[upd] / n_tot[upd])
        w = np.where(upd, count * n_b / np.maximum(n_tot, 1.0), 0.0)
        m2_new = m2 + m2_b + (delta * delta) * w
        count, mean, m2 = n_tot, mean_new, m2_new

    assert count is not None and mean is not None and m2 is not None
    var = np.where(count > 0, m2 / np.maximum(count, 1.0), 1.0)
    std = np.sqrt(np.maximum(var, 0.0))
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return StreamingScaler(
        mean=mean[:, :, None].astype(np.float32),
        std=std[:, :, None].astype(np.float32),
    )


class Cnn1VoteDataset:
    """Streaming dataset producing ``(B, 3, H, W)`` or ``(B, 2, H, W)`` float32 tensors."""

    def __init__(
        self,
        panel: VotePanel,
        day_indices: Sequence[int] | np.ndarray,
        markets: Sequence[str],
        window_days: int = 64,
        row_order: str = "family",
        custom_row_perm: np.ndarray | None = None,
        return_dict: bool = False,
        row_mode: str = "full",
        cs_table: tuple[np.ndarray, list[tuple[str, str, int]]] | None = None,
        cs_tables: dict[str, tuple[np.ndarray, list[tuple[str, str, int]]]] | None = None,
        include_market_flag: bool = True,
        active_row_mask: np.ndarray | None = None,
    ) -> None:
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")
        if row_order not in ("family", "correlation"):
            raise ValueError(f"row_order must be 'family' or 'correlation', got {row_order!r}")
        if row_mode not in ("full", "cross_section"):
            raise ValueError(f"row_mode must be 'full' or 'cross_section', got {row_mode!r}")

        day_arr = np.asarray(day_indices, dtype=np.int64)
        if day_arr.ndim != 1:
            raise ValueError(f"day_indices must be 1D, got shape {day_arr.shape}")
        if len(day_arr) > 0 and (int(day_arr.min()) < 0 or int(day_arr.max()) >= panel.n_days):
            raise ValueError(
                f"day_indices out of bounds for panel with {panel.n_days} days: "
                f"[{int(day_arr.min())}, {int(day_arr.max())}]"
            )
        mkt_list = list(markets)
        if len(day_arr) != len(mkt_list):
            raise ValueError(
                f"day_indices ({len(day_arr)}) and markets ({len(mkt_list)}) length mismatch"
            )
        bad_mkts = set(mkt_list) - VALID_MARKETS
        if bad_mkts:
            raise ValueError(f"invalid market names: {sorted(bad_mkts)}")

        self._panel = panel
        self._day_indices = day_arr
        self._markets = mkt_list
        self.window_days = int(window_days)
        self.row_order = row_order
        self.row_mode = row_mode
        self.return_dict = bool(return_dict)
        self.include_market_flag = bool(include_market_flag)
        self._cs_mats: dict[str, np.ndarray] | None = None
        self._eq_sessions = panel.equity_session_indices()

        if row_mode == "cross_section":
            if cs_tables is not None:
                tables = cs_tables
            elif cs_table is not None:
                tables = {"equity": cs_table, "crypto": cs_table}
            else:
                tables = build_market_cross_section_tables(panel)
            base_specs_cs = list(
                tables["equity"][1] if "equity" in tables else next(iter(tables.values()))[1]
            )
            n_cs = len(base_specs_cs)
            if custom_row_perm is not None:
                perm = np.asarray(custom_row_perm, dtype=np.int64)
            else:
                perm = np.arange(n_cs, dtype=np.int64)
            if active_row_mask is not None:
                mask_arr = np.asarray(active_row_mask, dtype=bool)
                if mask_arr.ndim != 1 or len(mask_arr) != n_cs:
                    raise ValueError(
                        f"active_row_mask must be a 1D bool array of length {n_cs}, "
                        f"got shape {mask_arr.shape}"
                    )
                perm = perm[mask_arr[perm]]
            if custom_row_perm is not None or active_row_mask is not None:
                mats = {mkt: tbl[0][:, perm] for mkt, tbl in tables.items()}
                specs = [base_specs_cs[int(i)] for i in perm]
            else:
                mats = {mkt: tbl[0] for mkt, tbl in tables.items()}
                specs = base_specs_cs
            self._cs_mats = mats
            self._row_perm = perm
            self._row_specs = list(specs)
            return

        base_specs = _base_row_specs(panel)
        n_rows = len(base_specs)
        if row_order == "family":
            perm = _family_row_order(panel)
        elif custom_row_perm is not None:
            perm = np.asarray(custom_row_perm, dtype=np.int64)
            if perm.ndim != 1 or len(perm) != n_rows or not np.array_equal(
                np.sort(perm), np.arange(n_rows, dtype=np.int64)
            ):
                raise ValueError(
                    f"custom_row_perm must be a 1D permutation of 0..{n_rows - 1}, "
                    f"got shape {perm.shape}"
                )
        else:
            perm = _family_row_order(panel)

        if active_row_mask is not None:
            mask_arr = np.asarray(active_row_mask, dtype=bool)
            if mask_arr.ndim != 1 or len(mask_arr) != n_rows:
                raise ValueError(
                    f"active_row_mask must be a 1D bool array of length {n_rows}, "
                    f"got shape {mask_arr.shape}"
                )
            perm = perm[mask_arr[perm]]

        self._row_perm = perm
        self._row_specs = [base_specs[int(i)] for i in perm]

    @property
    def in_channels(self) -> int:
        return 3 if self.include_market_flag else 2

    @property
    def n_rows(self) -> int:
        return len(self._row_perm)

    @property
    def row_perm(self) -> np.ndarray:
        return self._row_perm.copy()

    @property
    def row_specs(self) -> list[tuple[str, str, int]]:
        """Ordered ``(family, feature_name, asset_idx)`` metadata for each row ``0..H-1``."""
        return list(self._row_specs)

    def __len__(self) -> int:
        return int(len(self._day_indices))

    def _slice_day_rows(self, day_idx: int, market: str = "equity") -> np.ndarray:
        """Build ``(H, W)`` float32 table for a single panel day index (with NaNs intact)."""
        w = self.window_days
        p = self._panel
        use_eq_sessions = market == "equity" and len(self._eq_sessions) < p.n_days

        def _slice(arr: np.ndarray) -> np.ndarray:
            if use_eq_sessions:
                return p.slice_window_sessions(arr, day_idx, w, self._eq_sessions)
            return p.slice_window(arr, day_idx, w)

        if self._cs_mats is not None:
            # (W, H_cs) -> (H_cs, W)
            return _slice(self._cs_mats[market]).transpose(1, 0)
        blocks: list[np.ndarray] = []
        if p.n_assets > 0 and p.n_asset_features > 0:
            # (W, A, Fa) -> (A, Fa, W) -> (A * Fa, W)
            a_win = _slice(p.adj_asset)
            blocks.append(a_win.transpose(1, 2, 0).reshape(p.n_assets * p.n_asset_features, w))
        if p.n_market_features > 0:
            # (W, Fm) -> (Fm, W)
            m_win = _slice(p.adj_market)
            blocks.append(m_win.transpose(1, 0))
        if p.n_assets > 0:
            # (W, A, 3) -> (A, 3, W) -> (A * 3, W)
            nm_win = _slice(p.news_meta)
            blocks.append(nm_win.transpose(1, 2, 0).reshape(p.n_assets * len(NEWS_META_COLS), w))
        if not blocks:
            return np.empty((0, w), dtype=np.float32)
        base = np.concatenate(blocks, axis=0)
        return base[self._row_perm]

    def get_batch(self, indices: np.ndarray) -> torch.Tensor | dict[str, torch.Tensor]:
        """Return ``(B, C, H, W)`` tensor (``C=3`` or ``2``), or dict when ``return_dict``."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = len(idx_arr)
        if self.return_dict:
            ch0 = np.empty((bsz, 1, self.n_rows, self.window_days), dtype=np.float32)
            ch1 = np.empty((bsz, 1, self.n_rows, self.window_days), dtype=np.float32)
            ch2 = (
                np.empty((bsz, 1, self.n_rows, self.window_days), dtype=np.float32)
                if self.include_market_flag
                else None
            )
            for b, i in enumerate(idx_arr):
                mkt = self._markets[i]
                rows = self._slice_day_rows(int(self._day_indices[i]), mkt)
                valid = np.isfinite(rows)
                ch0[b, 0] = rows
                ch1[b, 0] = valid.astype(np.float32)
                if ch2 is not None:
                    ch2[b, 0] = 1.0 if mkt == "crypto" else 0.0
            out_dict: dict[str, torch.Tensor] = {
                "x": torch.from_numpy(ch0),
                "mask": torch.from_numpy(ch1),
            }
            if ch2 is not None:
                out_dict["market_flag"] = torch.from_numpy(ch2)
            return out_dict

        n_ch = 3 if self.include_market_flag else 2
        out = np.empty((bsz, n_ch, self.n_rows, self.window_days), dtype=np.float32)
        for b, i in enumerate(idx_arr):
            mkt = self._markets[i]
            rows = self._slice_day_rows(int(self._day_indices[i]), mkt)
            valid = np.isfinite(rows)
            out[b, 0] = np.where(valid, rows, 0.0)
            out[b, 1] = valid.astype(np.float32)
            if self.include_market_flag:
                out[b, 2] = 1.0 if mkt == "crypto" else 0.0
        return torch.from_numpy(out)


class SpatialLayerNorm2d(nn.Module):
    """Native NCHW LayerNorm via ``GroupNorm(1, C)`` (zero permute copies; D-089)."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim not in (3, 4):
            raise ValueError(f"SpatialLayerNorm2d expects 3D or 4D tensor, got {x.ndim}D")
        return self.norm(x)


class SpatialPyramidPool2d(nn.Module):
    """Multi-scale adaptive max pooling over ``levels`` (default ``(1, 2, 4)``)."""

    def __init__(self, levels: Sequence[int] = (1, 2, 4)) -> None:
        super().__init__()
        lvls = tuple(int(lvl) for lvl in levels)
        if not lvls or any(lvl < 1 for lvl in lvls):
            raise ValueError(f"SPP levels must be non-empty positive ints, got {levels!r}")
        self.levels = lvls

    @property
    def out_multiplier(self) -> int:
        return sum(lvl * lvl for lvl in self.levels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [F.adaptive_max_pool2d(x, (lvl, lvl)).flatten(1) for lvl in self.levels]
        return torch.cat(parts, dim=1)


class _SafeMaxPool2d(nn.Module):
    """``MaxPool2d(pool)`` that clamps kernel/stride when ``H < pool`` or ``W < pool``."""

    def __init__(self, pool: int) -> None:
        super().__init__()
        self.pool = int(pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kh = min(self.pool, int(x.shape[-2]))
        kw = min(self.pool, int(x.shape[-1]))
        if kh <= 1 and kw <= 1:
            return x
        return F.max_pool2d(x, kernel_size=(kh, kw), stride=(kh, kw), ceil_mode=True)


class _SafeMaxPool1d(nn.Module):
    """``MaxPool1d(pool)`` that clamps kernel/stride when ``W < pool``."""

    def __init__(self, pool: int) -> None:
        super().__init__()
        self.pool = int(pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kw = min(self.pool, int(x.shape[-1]))
        if kw <= 1:
            return x
        return F.max_pool1d(x, kernel_size=kw, stride=kw, ceil_mode=True)


def _make_activation(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "silu":
        return nn.SiLU()
    if name == "mish":
        return nn.Mish()
    raise ValueError(f"unsupported activation: {name!r}")


class SpatialPyramidPool1d(nn.Module):
    """Multi-scale 1D adaptive max pooling over ``levels`` along the time axis."""

    def __init__(self, levels: Sequence[int] = (1, 2, 4)) -> None:
        super().__init__()
        lvls = tuple(int(lvl) for lvl in levels)
        if not lvls or any(lvl < 1 for lvl in lvls):
            raise ValueError(f"SPP levels must be non-empty positive ints, got {levels!r}")
        self.levels = lvls

    @property
    def out_multiplier(self) -> int:
        return sum(self.levels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [F.adaptive_max_pool1d(x, lvl).flatten(1) for lvl in self.levels]
        return torch.cat(parts, dim=1)


class _TemporalResBlock1d(nn.Module):
    """Residual 1D temporal convolution block with GroupNorm(1, C) and safe pooling."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel: int,
        pool: int,
        activation: str,
        dropout: float = 0.1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        pad1 = dilation * (kernel // 2)
        pad2 = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=pad1, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, c_out)
        self.act1 = _make_activation(activation)
        self.drop = nn.Dropout(dropout * 0.5)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=kernel, padding=pad2)
        self.norm2 = nn.GroupNorm(1, c_out)
        self.skip: nn.Module = (
            nn.Identity() if c_in == c_out else nn.Conv1d(c_in, c_out, kernel_size=1)
        )
        self.act_out = _make_activation(activation)
        self.pool = _SafeMaxPool1d(pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act1(self.norm1(self.conv1(x))))
        h = self.norm2(self.conv2(h))
        skip = self.skip(x)
        if h.shape[-1] != skip.shape[-1]:
            h = h[..., : skip.shape[-1]]
        return self.pool(self.act_out(h + skip))


class VoteCnn1(nn.Module):
    """Phase 9a CNN #1 vote model outputting 3-class market logits ``(B, 3)``."""

    def __init__(
        self,
        in_channels: int,
        cfg: VoteCnn1Cfg,
        dropout: float = 0.1,
        n_rows: int | None = None,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        self.in_channels = int(in_channels)
        self.cfg = cfg
        self.conv_dim = cfg.conv_dim
        self.use_spp = cfg.use_spp
        self.temporal_1d = bool(getattr(cfg, "temporal_1d", False))
        self.n_rows = int(n_rows) if n_rows is not None else None
        self.temporal_stem: nn.Sequential | None = None

        blocks: list[nn.Module] = []
        if self.temporal_1d:
            if cfg.conv_dim != 1:
                raise ValueError(
                    f"temporal_1d=True requires conv_dim=1, got conv_dim={cfg.conv_dim!r}"
                )
            if self.n_rows is None or self.n_rows < 1:
                raise ValueError(
                    f"n_rows must be a positive integer when temporal_1d=True, got {n_rows!r}"
                )
            c0 = cfg.channels[0]
            self.temporal_stem = nn.Sequential(
                nn.Conv1d(self.in_channels * self.n_rows, c0, kernel_size=1),
                nn.GroupNorm(1, c0),
                _make_activation(cfg.activation),
                nn.Dropout(dropout),
            )
            c_in = c0
            for idx, c_out in enumerate(cfg.channels):
                dilation = 2 if idx == 1 else 1
                blocks.append(
                    _TemporalResBlock1d(
                        c_in=c_in,
                        c_out=c_out,
                        kernel=cfg.kernel,
                        pool=cfg.pool,
                        activation=cfg.activation,
                        dropout=dropout,
                        dilation=dilation,
                    )
                )
                c_in = c_out
        else:
            c_in = int(in_channels)
            pad = cfg.kernel // 2
            for c_out in cfg.channels:
                if cfg.conv_dim == 2:
                    blocks.append(
                        nn.Sequential(
                            nn.Conv2d(c_in, c_out, kernel_size=cfg.kernel, padding=pad),
                            SpatialLayerNorm2d(c_out),
                            _make_activation(cfg.activation),
                            _SafeMaxPool2d(cfg.pool),
                        )
                    )
                elif cfg.conv_dim == 1:
                    blocks.append(
                        nn.Sequential(
                            nn.Conv1d(c_in, c_out, kernel_size=cfg.kernel, padding=pad),
                            SpatialLayerNorm2d(c_out),
                            _make_activation(cfg.activation),
                            _SafeMaxPool1d(cfg.pool),
                        )
                    )
                else:
                    raise ValueError(f"unsupported conv_dim: {cfg.conv_dim!r}")
                c_in = c_out

        self.conv_blocks = nn.Sequential(*blocks)

        c_last = cfg.channels[-1]
        if cfg.use_spp:
            if self.temporal_1d:
                self.spp: SpatialPyramidPool2d | SpatialPyramidPool1d | None = (
                    SpatialPyramidPool1d(cfg.spp_levels)
                )
            else:
                self.spp = SpatialPyramidPool2d(cfg.spp_levels)
            pooled_dim = c_last * self.spp.out_multiplier
        else:
            self.spp = None
            pooled_dim = 2 * c_last

        self.pooled_dim = pooled_dim
        head_hidden = c_last
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, head_hidden),
            _make_activation(cfg.activation),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, NUM_CLASSES),
        )
        self.aux_ret_head = nn.Linear(pooled_dim, 1)

        self._init_weights(cfg.init)

    def _init_weights(self, init: str) -> None:
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                if init == "xavier_normal":
                    nn.init.xavier_normal_(mod.weight)
                elif init == "kaiming_normal":
                    nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
                else:
                    raise ValueError(f"unsupported init: {init!r}")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        market_flag: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if mask is None and market_flag is not None:
            raise ValueError("market_flag cannot be provided without mask")
        if mask is not None:
            clean_x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            if market_flag is not None:
                x = torch.cat([clean_x, mask, market_flag], dim=1)
            else:
                x = torch.cat([clean_x, mask], dim=1)
        if x.ndim != 4:
            raise ValueError(f"VoteCnn1 expects 4D input (B, C, H, W), got {tuple(x.shape)}")
        if self.temporal_1d:
            bsz, ch, rows, width = x.shape
            if ch != self.in_channels or rows != self.n_rows:
                raise ValueError(
                    f"VoteCnn1(temporal_1d=True) expects "
                    f"(B, {self.in_channels}, {self.n_rows}, W), got {tuple(x.shape)}"
                )
            assert self.temporal_stem is not None
            seq = self.temporal_stem(x.reshape(bsz, ch * rows, width))
            for block in self.conv_blocks:
                seq = block(seq)
            if self.spp is not None:
                pooled = self.spp(seq)
            else:
                avg_p = F.adaptive_avg_pool1d(seq, 1).flatten(1)
                max_p = F.adaptive_max_pool1d(seq, 1).flatten(1)
                pooled = torch.cat([avg_p, max_p], dim=1)
        else:
            use_ckpt = (
                self.training and torch.is_grad_enabled() and x.is_cuda and x.shape[-2] > 4096
            )
            if self.conv_dim == 2:
                feat = x
                for block in self.conv_blocks:
                    feat = (
                        checkpoint(block, feat, use_reentrant=False) if use_ckpt else block(feat)
                    )
            else:
                bsz, ch, rows, width = x.shape
                seq = x.permute(0, 2, 1, 3).reshape(bsz * rows, ch, width)
                for block in self.conv_blocks:
                    seq = checkpoint(block, seq, use_reentrant=False) if use_ckpt else block(seq)
                c_out = seq.shape[1]
                feat = seq.reshape(bsz, rows, c_out, -1).permute(0, 2, 1, 3)

            if self.spp is not None:
                pooled = self.spp(feat)
            else:
                avg_p = F.adaptive_avg_pool2d(feat, 1).flatten(1)
                max_p = F.adaptive_max_pool2d(feat, 1).flatten(1)
                pooled = torch.cat([avg_p, max_p], dim=1)

        logits = self.head(pooled)
        if return_aux:
            aux_pred = self.aux_ret_head(pooled).squeeze(-1)
            return logits, aux_pred
        if self.training and torch.is_grad_enabled():
            logits = logits + 0.0 * self.aux_ret_head(pooled).sum()
        return logits


def compute_balanced_class_weights(
    y_fit: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Compute inverse-frequency class weights strictly from fit split ``y_fit`` in ``{-1,0,1}``.

    Returns float32 array of shape ``(num_classes,)`` where ``w[c] = N / (K * count[c])`` for
    observed classes (and ``0.0`` for unseen classes, or all ``1.0`` if empty).
    """
    y_cls = np.asarray(y_fit, dtype=np.int64) + 1
    if len(y_cls) == 0:
        return np.ones(num_classes, dtype=np.float32)
    counts = np.bincount(y_cls, minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return np.ones(num_classes, dtype=np.float32)
    weights = np.where(counts > 0.0, total / (float(num_classes) * np.maximum(counts, 1.0)), 0.0)
    return weights.astype(np.float32)


def _compute_class_weights(
    y_fit: np.ndarray,
    mode: str,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray | None:
    """Compute class weights strictly from fit split ``y_fit`` in ``{-1,0,1}``.

    Modes:
    - ``"none"``: returns ``None``.
    - ``"balanced"``: inverse-frequency ``N / (K * count[c])``.
    - ``"sqrt_balanced"``: ``sqrt(N / (K * count[c]))`` for present classes, normalized so
      the mean over present classes is ``1.0`` (absent classes get ``1.0``).
    """
    if mode == "none":
        return None
    if mode == "balanced":
        return compute_balanced_class_weights(y_fit, num_classes=num_classes)
    if mode == "sqrt_balanced":
        y_cls = np.asarray(y_fit, dtype=np.int64) + 1
        if len(y_cls) == 0:
            return np.ones(num_classes, dtype=np.float32)
        counts = np.bincount(y_cls, minlength=num_classes).astype(np.float64)
        total = float(counts.sum())
        if total <= 0.0:
            return np.ones(num_classes, dtype=np.float32)
        present = counts > 0.0
        inv_freq = np.where(present, total / (float(num_classes) * np.maximum(counts, 1.0)), 0.0)
        sqrt_w = np.sqrt(inv_freq)
        mean_present = float(sqrt_w[present].mean())
        weights = np.where(present, sqrt_w / mean_present, 1.0)
        return weights.astype(np.float32)
    raise ValueError(f"unsupported class_weight_mode {mode!r}")


def cnn1_vote_loss(
    logits: torch.Tensor,
    y_cls: torch.Tensor,
    *,
    class_weights: torch.Tensor | None = None,
    directional_loss_weight: float = 0.0,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Weighted CE (or focal loss when ``focal_gamma > 0``) + optional directional BCE."""
    if focal_gamma < 0.0:
        raise ValueError(f"focal_gamma must be >= 0.0, got {focal_gamma}")
    if focal_gamma > 0.0:
        ce_raw = F.cross_entropy(logits, y_cls, reduction="none")
        pt = torch.exp(-ce_raw).clamp(min=1e-7, max=1.0)
        focal_mod = (1.0 - pt) ** float(focal_gamma)
        per_sample = focal_mod * ce_raw
        if class_weights is not None:
            per_sample = per_sample * class_weights[y_cls]
        ce = per_sample.mean()
    else:
        ce = F.cross_entropy(logits, y_cls, weight=class_weights)
    if directional_loss_weight <= 0.0:
        return ce
    non_flat = y_cls != 1
    dir_logit = logits[:, 2] - logits[:, 0]
    dir_target = (y_cls == 2).to(dtype=dir_logit.dtype)
    dir_elem = F.binary_cross_entropy_with_logits(dir_logit, dir_target, reduction="none")
    nf_f = non_flat.to(dtype=dir_elem.dtype)
    dir_loss = (dir_elem * nf_f).sum() / nf_f.sum().clamp_min(1.0)
    return ce + float(directional_loss_weight) * dir_loss


def masked_aux_huber_loss(
    aux_pred: torch.Tensor,
    y_cont: torch.Tensor | None,
    beta: float = 1.0,
) -> torch.Tensor:
    """NaN-safe Smooth L1 (Huber) auxiliary loss on continuous excess-return targets."""
    if y_cont is None:
        return aux_pred.sum() * 0.0
    pred = aux_pred.reshape(-1)
    target = y_cont.reshape(-1)
    mask = torch.isfinite(target)
    safe_pred = torch.where(mask, pred, torch.zeros_like(pred))
    safe_target = torch.where(mask, target.to(dtype=pred.dtype), torch.zeros_like(pred))
    elem = F.smooth_l1_loss(safe_pred, safe_target, reduction="none", beta=beta)
    m_f = mask.to(dtype=elem.dtype)
    return (elem * m_f).sum() / m_f.sum().clamp_min(1.0)


def _forward_model_aux(
    model: nn.Module,
    batch: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        logits, aux_pred = model(**batch, return_aux=True)
    else:
        logits, aux_pred = model(batch, return_aux=True)
    return logits.float(), aux_pred.float()


def _make_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup 0.05 -> 1.0 over ``warmup_frac`` of steps, then cosine decay to 0.05."""
    total = max(1, int(total_steps))
    warmup_steps = max(1, int(total * float(warmup_frac)))
    decay_steps = max(1, total - warmup_steps)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.05 + 0.95 * (float(step) / float(warmup_steps))
        progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def train_cnn1_one(
    build_model: Callable[[], nn.Module],
    dataset: StreamingDataset,
    y: np.ndarray,
    inner: Inner,
    ms: ModelSettings,
    plan: DevicePlan,
    seed: int,
    *,
    batch_size: int | None = None,
    use_scaler: bool = True,
    scaler: StreamingScaler | None = None,
    scaler_mode: str | None = None,
    warmup_frac: float | None = None,
    class_weight_mode: str = "balanced",
    directional_loss_weight: float = 0.0,
    focal_gamma: float = 0.0,
    y_cont: np.ndarray | None = None,
    aux_ret_loss_weight: float | None = None,
    aux_huber_beta: float = 1.0,
    resources_cfg: ResourcesCfg | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FittedStreaming:
    """Train one CNN #1 seed with fit-only class weights, focal loss, and directional BCE."""
    if class_weight_mode not in ("none", "balanced", "sqrt_balanced"):
        raise ValueError(f"unsupported class_weight_mode {class_weight_mode!r}")
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    bs = batch_size or ms.batch_size
    dev = torch.device(plan.device)
    y_arr = np.asarray(y, dtype=np.int64)
    y_cls = y_arr + 1
    y_cont_arr = np.asarray(y_cont, dtype=np.float32) if y_cont is not None else None
    if y_cont_arr is not None and len(y_cont_arr) != len(y_arr):
        raise ValueError(f"y_cont length ({len(y_cont_arr)}) must match y ({len(y_arr)})")

    cw_np = _compute_class_weights(y_arr[inner.fit], class_weight_mode)
    cw_tensor: torch.Tensor | None = (
        torch.as_tensor(cw_np, dtype=torch.float32, device=dev) if cw_np is not None else None
    )

    model = build_model().to(dev)
    resolved_scaler_mode = (
        scaler_mode
        if scaler_mode is not None
        else str(getattr(getattr(model, "cfg", None), "scaler_mode", "pixel"))
    )
    if use_scaler and scaler is None:
        scaler = fit_cnn1_scaler(dataset, inner.fit, bs, scaler_mode=resolved_scaler_mode)
    elif not use_scaler:
        scaler = None

    resolved_warmup_frac = (
        float(warmup_frac)
        if warmup_frac is not None
        else float(getattr(getattr(model, "cfg", None), "warmup_frac", 0.0))
    )
    aux_w = (
        float(aux_ret_loss_weight)
        if aux_ret_loss_weight is not None
        else float(getattr(getattr(model, "cfg", None), "aux_ret_loss_weight", 0.0))
    )
    use_aux = aux_w > 0.0 and y_cont_arr is not None
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=ms.lr,
        weight_decay=ms.weight_decay,
        fused=plan.fused_adamw or None,
    )
    n_batches = max(1, math.ceil(len(inner.fit) / bs))
    steps_per_epoch = max(1, math.ceil(n_batches / ms.accum_steps))
    total_steps = max(1, ms.max_epochs * steps_per_epoch)
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = (
        _make_warmup_cosine_scheduler(opt, total_steps, resolved_warmup_frac)
        if resolved_warmup_frac > 0.0
        else None
    )
    probe_idx = inner.fit[: min(bs, len(inner.fit))]
    probe_batch = _apply_scaler(_to_device(dataset.get_batch(probe_idx), dev), scaler)
    fwd, compiled = _maybe_compile_streaming(model, plan, probe_batch)
    del probe_batch
    cast = (
        (lambda: torch.autocast(dev.type, dtype=torch.bfloat16))
        if plan.autocast
        else contextlib.nullcontext
    )
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64

    best, best_state, best_epoch, bad, hist = np.inf, None, -1, 0, []
    now_fn = clock or (lambda: datetime.now(UTC))

    for epoch in range(ms.max_epochs):
        if resources_cfg is not None and in_blackout(now_fn(), resources_cfg.train_blackout_et):
            raise ResourceError("entered training blackout window during streaming epoch")
        model.train()
        order = rng.permutation(inner.fit)
        opt.zero_grad(set_to_none=True)
        for step, start in enumerate(range(0, len(order), bs)):
            idx = order[start : start + bs]
            batch = _apply_scaler(_to_device(dataset.get_batch(idx), dev), scaler)
            yb = _to_device(torch.as_tensor(y_cls[idx], dtype=torch.int64), dev)
            with cast():
                if use_aux:
                    logits, aux_pred = _forward_model_aux(fwd, batch)
                else:
                    logits = _forward_model(fwd, batch).float()
                    aux_pred = None
                total_loss = cnn1_vote_loss(
                    logits,
                    yb,
                    class_weights=cw_tensor,
                    directional_loss_weight=directional_loss_weight,
                    focal_gamma=focal_gamma,
                )
                if use_aux and aux_pred is not None and y_cont_arr is not None:
                    yb_cont = _to_device(
                        torch.as_tensor(y_cont_arr[idx], dtype=torch.float32), dev
                    )
                    total_loss = total_loss + aux_w * masked_aux_huber_loss(
                        aux_pred, yb_cont, beta=aux_huber_beta
                    )
                loss = total_loss / ms.accum_steps
            loss.backward()
            last = start + bs >= len(order)
            if (step + 1) % ms.accum_steps == 0 or last:
                nn.utils.clip_grad_norm_(model.parameters(), ms.grad_clip)
                opt.step()
                if scheduler is not None:
                    scheduler.step()
                opt.zero_grad(set_to_none=True)

        model.eval()
        val_loss_acc = torch.zeros((), dtype=acc_dtype, device=dev)
        val_n = 0
        with torch.no_grad(), cast():
            for start in range(0, len(inner.val), bs):
                idx = inner.val[start : start + bs]
                batch = _apply_scaler(_to_device(dataset.get_batch(idx), dev), scaler)
                yb = _to_device(torch.as_tensor(y_cls[idx], dtype=torch.int64), dev)
                logits = _forward_model(fwd, batch).float()
                batch_loss = cnn1_vote_loss(
                    logits,
                    yb,
                    class_weights=cw_tensor,
                    directional_loss_weight=directional_loss_weight,
                    focal_gamma=focal_gamma,
                )
                val_loss_acc += (batch_loss * len(idx)).to(acc_dtype)
                val_n += len(idx)
        val_loss = val_loss_acc.item() / max(val_n, 1)
        hist.append(val_loss)
        if val_loss < best - ms.min_delta:
            best, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= ms.patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        del best_state
    del opt, fwd, scheduler
    if compiled:
        torch._dynamo.reset()
    fitted = FittedStreaming(
        model=model,
        scaler=scaler,
        device=plan.device,
        history=hist,
        best_epoch=best_epoch,
        compiled=compiled,
    )
    if len(inner.cal) and ms.calibration == "temperature":
        cal_logits = fitted.logits_for(dataset, inner.cal, bs)
        fitted.temperature = fit_temperature(cal_logits, y_cls[inner.cal])
    if dev.type == "cuda":
        fitted.model.to("cpu")
        if fitted.scaler is not None:
            fitted.scaler.clear_device_cache()
        gc.collect()
        torch.cuda.empty_cache()
    return fitted


def train_cnn1_seeds(
    build_model: Callable[[], nn.Module],
    dataset: StreamingDataset,
    y: np.ndarray,
    inner: Inner,
    ms: ModelSettings,
    plan: DevicePlan,
    *,
    base_seed: int = 0,
    batch_size: int | None = None,
    use_scaler: bool = True,
    scaler_mode: str | None = None,
    warmup_frac: float | None = None,
    class_weight_mode: str = "balanced",
    directional_loss_weight: float = 0.0,
    focal_gamma: float = 0.0,
    y_cont: np.ndarray | None = None,
    aux_ret_loss_weight: float | None = None,
    aux_huber_beta: float = 1.0,
    resources_cfg: ResourcesCfg | None = None,
) -> list[FittedStreaming]:
    """Train ``ms.seeds`` independent CNN #1 seeds with balanced/focal/directional loss."""
    bs = batch_size or ms.batch_size
    scaler_bs = max(bs, 8)
    if use_scaler:
        if scaler_mode is None:
            _probe = build_model()
            resolved_scaler_mode = str(
                getattr(getattr(_probe, "cfg", None), "scaler_mode", "pixel")
            )
            del _probe
        else:
            resolved_scaler_mode = scaler_mode
        shared_scaler: StreamingScaler | None = fit_cnn1_scaler(
            dataset, inner.fit, scaler_bs, scaler_mode=resolved_scaler_mode
        )
    else:
        shared_scaler = None
    return [
        train_cnn1_one(
            build_model,
            dataset,
            y,
            inner,
            ms,
            plan,
            base_seed + k,
            batch_size=batch_size,
            use_scaler=use_scaler,
            scaler=shared_scaler,
            scaler_mode=scaler_mode,
            warmup_frac=warmup_frac,
            class_weight_mode=class_weight_mode,
            directional_loss_weight=directional_loss_weight,
            focal_gamma=focal_gamma,
            y_cont=y_cont,
            aux_ret_loss_weight=aux_ret_loss_weight,
            aux_huber_beta=aux_huber_beta,
            resources_cfg=resources_cfg,
        )
        for k in range(ms.seeds)
    ]


__all__ = [
    "Cnn1VoteDataset",
    "SpatialLayerNorm2d",
    "SpatialPyramidPool1d",
    "SpatialPyramidPool2d",
    "VoteCnn1",
    "active_market_row_indices",
    "build_cross_section_table",
    "build_market_cross_section_tables",
    "cnn1_vote_loss",
    "compute_balanced_class_weights",
    "compute_correlation_row_order",
    "filter_active_market_rows",
    "fit_cnn1_scaler",
    "masked_aux_huber_loss",
    "train_cnn1_one",
    "train_cnn1_seeds",
]
