"""Phase 9a CNN #1 vote model & streaming dataset (docs/components/09_vote_models.md §3.2; D-083).

Builds ``(B, 3, H, W)`` 2D numeric-feature tables over ``W = 64`` trading days:
- channel 0: LLM-adjusted numeric value (``NaN -> 0.0``)
- channel 1: finite validity mask (``1.0`` where finite, ``0.0`` where ``NaN``)
- channel 2: constant market flag (``0.0`` for ``equity``, ``1.0`` for ``crypto``)

Architecture:
- 4 conv blocks (``channels = [32, 64, 128, 256]``): ``Conv -> spatial LayerNorm -> GELU -> Pool``
  with ``conv_dim == 2`` baseline or ``conv_dim == 1`` over-time fallback (EXP-005).
- Spatial Pyramid Pooling ``(1, 2, 4)`` baseline or global avg+max pooling ablation (EXP-013).
- Classifier head ``Linear(pooled, 256) -> activation -> Dropout -> Linear(256, 3)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.cluster.hierarchy import leaves_list, linkage
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qt.common.config import VoteCnn1Cfg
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


def build_cross_section_table(panel: VotePanel) -> tuple[np.ndarray, list[tuple[str, str, int]]]:
    """Summarize each day's ``(A, Fa)`` panel into a compact ``(T, H_cs)`` cross-sectional table.

    Strictly per-day (zero cross-day lookahead; D-090):
    - For each asset feature ``f``: ``[nanmean, nanstd, p10, p50, p90]`` across tracked assets.
    - All ``Fm`` market features verbatim.
    - Cross-sectional ``nanmean`` of the 3 ``news_meta`` columns.
    Rows are ordered by ``(family, feature_name)``.
    """
    n_t = panel.n_days
    n_fa = panel.n_asset_features
    n_fm = panel.n_market_features
    n_nm = len(NEWS_META_COLS) if panel.n_assets > 0 else 0

    specs: list[tuple[str, str, int]] = []
    cols: list[np.ndarray] = []

    if panel.n_assets > 0 and n_fa > 0:
        # Compute in chunks of 256 days so RAM stays tiny on full 10-year panels.
        cs_asset = np.full((n_t, n_fa * len(_CS_STATS)), np.nan, dtype=np.float32)
        for s0 in range(0, n_t, 256):
            s1 = min(n_t, s0 + 256)
            chunk = np.asarray(panel.adj_asset[s0:s1], dtype=np.float32)  # (dt, A, Fa)
            with np.errstate(all="ignore"):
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
            chunk = np.asarray(panel.news_meta[s0:s1], dtype=np.float32)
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


class Cnn1VoteDataset:
    """Streaming dataset producing ``(B, 3, H, W)`` float32 tensors for CNN #1."""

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
        self._cs_mat: np.ndarray | None = None

        if row_mode == "cross_section":
            mat, specs = cs_table if cs_table is not None else build_cross_section_table(panel)
            n_cs = len(specs)
            if custom_row_perm is not None:
                perm = np.asarray(custom_row_perm, dtype=np.int64)
                mat = mat[:, perm]
                specs = [specs[int(i)] for i in perm]
            else:
                perm = np.arange(n_cs, dtype=np.int64)
            self._cs_mat = mat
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

        self._row_perm = perm
        self._row_specs = [base_specs[int(i)] for i in perm]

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

    def _slice_day_rows(self, day_idx: int) -> np.ndarray:
        """Build ``(H, W)`` float32 table for a single panel day index (with NaNs intact)."""
        w = self.window_days
        p = self._panel
        if self._cs_mat is not None:
            # (W, H_cs) -> (H_cs, W)
            return p.slice_window(self._cs_mat, day_idx, w).transpose(1, 0)
        blocks: list[np.ndarray] = []
        if p.n_assets > 0 and p.n_asset_features > 0:
            # (W, A, Fa) -> (A, Fa, W) -> (A * Fa, W)
            a_win = p.slice_window(p.adj_asset, day_idx, w)
            blocks.append(a_win.transpose(1, 2, 0).reshape(p.n_assets * p.n_asset_features, w))
        if p.n_market_features > 0:
            # (W, Fm) -> (Fm, W)
            m_win = p.slice_window(p.adj_market, day_idx, w)
            blocks.append(m_win.transpose(1, 0))
        if p.n_assets > 0:
            # (W, A, 3) -> (A, 3, W) -> (A * 3, W)
            nm_win = p.slice_window(p.news_meta, day_idx, w)
            blocks.append(nm_win.transpose(1, 2, 0).reshape(p.n_assets * len(NEWS_META_COLS), w))
        if not blocks:
            return np.empty((0, w), dtype=np.float32)
        base = np.concatenate(blocks, axis=0)
        return base[self._row_perm]

    def get_batch(self, indices: np.ndarray) -> torch.Tensor | dict[str, torch.Tensor]:
        """Return ``(B, 3, H, W)`` tensor, or dict ``{x, mask, market_flag}`` if ``return_dict``."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = len(idx_arr)
        if self.return_dict:
            ch0 = np.empty((bsz, 1, self.n_rows, self.window_days), dtype=np.float32)
            ch1 = np.empty((bsz, 1, self.n_rows, self.window_days), dtype=np.float32)
            ch2 = np.empty((bsz, 1, self.n_rows, self.window_days), dtype=np.float32)
            for b, i in enumerate(idx_arr):
                rows = self._slice_day_rows(int(self._day_indices[i]))
                valid = np.isfinite(rows)
                ch0[b, 0] = rows
                ch1[b, 0] = valid.astype(np.float32)
                ch2[b, 0] = 1.0 if self._markets[i] == "crypto" else 0.0
            return {
                "x": torch.from_numpy(ch0),
                "mask": torch.from_numpy(ch1),
                "market_flag": torch.from_numpy(ch2),
            }

        out = np.empty((bsz, 3, self.n_rows, self.window_days), dtype=np.float32)
        for b, i in enumerate(idx_arr):
            rows = self._slice_day_rows(int(self._day_indices[i]))
            valid = np.isfinite(rows)
            out[b, 0] = np.where(valid, rows, 0.0)
            out[b, 1] = valid.astype(np.float32)
            out[b, 2] = 1.0 if self._markets[i] == "crypto" else 0.0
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
    raise ValueError(f"unsupported activation: {name!r}")


class VoteCnn1(nn.Module):
    """Phase 9a CNN #1 vote model outputting 3-class market logits ``(B, 3)``."""

    def __init__(
        self,
        in_channels: int,
        cfg: VoteCnn1Cfg,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        self.cfg = cfg
        self.conv_dim = cfg.conv_dim
        self.use_spp = cfg.use_spp

        blocks: list[nn.Module] = []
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
            self.spp: SpatialPyramidPool2d | None = SpatialPyramidPool2d(cfg.spp_levels)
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
    ) -> torch.Tensor:
        if (mask is None) != (market_flag is None):
            raise ValueError("mask and market_flag must both be provided or both be None")
        if mask is not None and market_flag is not None:
            x = torch.cat(
                [torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), mask, market_flag],
                dim=1,
            )
        if x.ndim != 4:
            raise ValueError(f"VoteCnn1 expects 4D input (B, C, H, W), got {tuple(x.shape)}")
        use_ckpt = self.training and torch.is_grad_enabled() and x.is_cuda and x.shape[-2] > 4096
        if self.conv_dim == 2:
            feat = x
            for block in self.conv_blocks:
                feat = checkpoint(block, feat, use_reentrant=False) if use_ckpt else block(feat)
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

        return self.head(pooled)


__all__ = [
    "Cnn1VoteDataset",
    "SpatialLayerNorm2d",
    "SpatialPyramidPool2d",
    "VoteCnn1",
    "compute_correlation_row_order",
]
