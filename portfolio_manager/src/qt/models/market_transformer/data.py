"""Dataset & feature builder for Phase 10b Market Transformer (doc 10 §4.2, D-084).

Builds per-order sequences ``(bars: (M, L, F_bar), context: (M, F_ctx), side: (N,))`` where unique
``(asset, day)`` bar/context windows are stored once and paired with buy/sell samples via
``window_idx: (N,)`` to avoid 2x 3D tensor duplication.

Target modes:
- ``"favorable"`` (Wave 4): non-negative favorable excursion ``y_fav >= 0``:
  - Buy  (``side = 0``): ``max(0, (ref_close - next_low)  / ref_close)``
  - Sell (``side = 1``): ``max(0, (next_high - ref_close) / ref_close)``
- ``"signed"`` (legacy): signed next-session favorable-extreme ``% move``:
  - Buy  (``side = 0``): ``(next_low  - ref_close) / ref_close`` (typically ``<= 0``)
  - Sell (``side = 1``): ``(next_high - ref_close) / ref_close`` (typically ``>= 0``)

All training data is strictly point-in-time (``decision_date < holdout.start`` and
``known_date < holdout.start``) and crypto L2 snapshots enforce ``released_at <= asof``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch
from torch.utils.data import Dataset

from qt.common.config import HoldoutCfg
from qt.models.train.scaler import Scaler
from qt.validation.holdout import check_training, in_holdout

SIDE_TO_INT: dict[str, int] = {"buy": 0, "sell": 1}
INT_TO_SIDE: dict[int, str] = {0: "buy", 1: "sell"}

BAR_FEATURE_NAMES: tuple[str, ...] = (
    "log_ret_1",
    "open_rel_close",
    "high_rel_close",
    "low_rel_close",
    "hl_range",
    "close_rel_ref",
    "log_vol_ratio",
    "vol_zscore",
)
BAR_DIM: int = len(BAR_FEATURE_NAMES)

CTX_FEATURE_NAMES: tuple[str, ...] = (
    "atr_pct",
    "rvol_20",
    "notional_over_adv",
    "is_crypto",
    "is_etf",
    "spread_bps",
    "quote_imbalance",
    "quote_available",
    "l2_spread_bps",
    "l2_imbalance",
    "l2_available",
    "l2_weighted_mid_bps",
    "l2_top5_imbalance",
    "l2_depth_ratio",
)
CTX_DIM: int = len(CTX_FEATURE_NAMES)


def normalize_side(side: str | int) -> int:
    """Convert ``'buy'/'sell'`` or ``0/1`` to canonical integer side (0=buy, 1=sell)."""
    if isinstance(side, (int, np.integer)) and not isinstance(side, bool):
        s = int(side)
        if s in (0, 1):
            return s
        raise ValueError(f"invalid integer side {side!r}; expected 0 (buy) or 1 (sell)")
    if isinstance(side, str):
        key = side.strip().lower()
        if key in SIDE_TO_INT:
            return SIDE_TO_INT[key]
    raise ValueError(f"invalid side {side!r}; expected 'buy', 'sell', 0, or 1")


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if np.isfinite(f) else default


def extract_quote_features(
    bid: float | None = None,
    ask: float | None = None,
    bid_size: float | None = None,
    ask_size: float | None = None,
) -> tuple[float, float, float]:
    """Compute ``(spread_bps, quote_imbalance, quote_available)`` from top-of-book IEX quote."""
    b = _safe_float(bid, -1.0)
    a = _safe_float(ask, -1.0)
    if b <= 0.0 or a <= 0.0 or b > a:
        return (0.0, 0.0, 0.0)
    mid = 0.5 * (b + a)
    spread_bps = ((a - b) / mid) * 1e4 if mid > 0.0 else 0.0
    bs = max(0.0, _safe_float(bid_size, 0.0))
    az = max(0.0, _safe_float(ask_size, 0.0))
    tot = bs + az
    imbalance = ((bs - az) / tot) if tot > 0.0 else 0.0
    return (float(spread_bps), float(imbalance), 1.0)


def extract_l2_features(
    bids: Sequence[Mapping[str, Any]] | None = None,
    asks: Sequence[Mapping[str, Any]] | None = None,
    spread_bps: float | None = None,
    imbalance: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute ``(l2_spread_bps, l2_imbalance, l2_available, l2_weighted_mid_bps,
    l2_top5_imbalance, l2_depth_ratio)`` from a ``raw_crypto_l2`` snapshot."""
    bids_list = list(bids) if bids else []
    asks_list = list(asks) if asks else []
    has_levels = bool(bids_list and asks_list)
    has_summary = spread_bps is not None or imbalance is not None
    if not has_levels and not has_summary:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def _parse(levels: Sequence[Mapping[str, Any]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for lv in levels:
            p = _safe_float(lv.get("p", lv.get("price")), -1.0)
            s = _safe_float(lv.get("s", lv.get("size")), -1.0)
            if p > 0.0 and s >= 0.0:
                out.append((p, s))
        return out

    b_lv = _parse(bids_list)
    a_lv = _parse(asks_list)

    sp = _safe_float(spread_bps, np.nan)
    imb = _safe_float(imbalance, np.nan)
    wmid_bps = 0.0
    top5_imb = 0.0
    depth_ratio = 0.0

    if b_lv and a_lv:
        best_bid = b_lv[0][0]
        best_ask = a_lv[0][0]
        mid = 0.5 * (best_bid + best_ask)
        if not np.isfinite(sp) and mid > 0.0:
            sp = ((best_ask - best_bid) / mid) * 1e4
        b_tot = sum(s for _, s in b_lv)
        a_tot = sum(s for _, s in a_lv)
        tot = b_tot + a_tot
        if not np.isfinite(imb) and tot > 0.0:
            imb = (b_tot - a_tot) / tot

        b5 = b_lv[:5]
        a5 = a_lv[:5]
        b5_sz = sum(s for _, s in b5)
        a5_sz = sum(s for _, s in a5)
        tot5 = b5_sz + a5_sz
        if tot5 > 0.0:
            top5_imb = (b5_sz - a5_sz) / tot5
            if mid > 0.0:
                b5_px = sum(p * s for p, s in b5) / b5_sz if b5_sz > 0 else best_bid
                a5_px = sum(p * s for p, s in a5) / a5_sz if a5_sz > 0 else best_ask
                wmid = (b5_px * a5_sz + a5_px * b5_sz) / tot5
                wmid_bps = ((wmid - mid) / mid) * 1e4
        depth_ratio = float(np.log1p(max(0.0, tot)))

    sp = 0.0 if not np.isfinite(sp) else float(sp)
    imb = 0.0 if not np.isfinite(imb) else float(imb)
    return (sp, imb, 1.0, float(wmid_bps), float(top5_imb), float(depth_ratio))


def compute_bar_window_features(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    prev_close: float | None = None,
) -> np.ndarray:
    """Transform a lookback window of ``L`` OHLCV bars into ``(L, BAR_DIM)`` float32 features."""
    o = np.asarray(opens, dtype=np.float64)
    h = np.asarray(highs, dtype=np.float64)
    lo = np.asarray(lows, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    v = np.maximum(0.0, np.asarray(volumes, dtype=np.float64))
    n = len(c)
    if n == 0:
        raise ValueError("bar window must be non-empty")

    safe_c = np.where(c > 0.0, c, np.nan)
    ref_close = float(safe_c[-1])
    if not np.isfinite(ref_close) or ref_close <= 0.0:
        raise ValueError(f"invalid ref_close {ref_close}")

    prev = np.empty_like(safe_c)
    prev[0] = prev_close if (prev_close is not None and prev_close > 0.0) else safe_c[0]
    prev[1:] = safe_c[:-1]
    log_ret = np.log(np.clip(safe_c / prev, 1e-6, 1e6))

    open_rel = (o - safe_c) / safe_c
    high_rel = (h - safe_c) / safe_c
    low_rel = (lo - safe_c) / safe_c
    hl_range = (h - lo) / safe_c
    close_rel_ref = (safe_c - ref_close) / ref_close

    mean_v = float(np.nanmean(v)) if n > 0 else 0.0
    std_v = float(np.nanstd(v)) if n > 0 else 0.0
    log_vol_ratio = np.log((v + 1.0) / (mean_v + 1.0))
    vol_z = (v - mean_v) / (std_v + 1e-8)

    feats = np.stack(
        [log_ret, open_rel, high_rel, low_rel, hl_range, close_rel_ref, log_vol_ratio, vol_z],
        axis=-1,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_atr_and_rvol(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atr_window: int = 14,
) -> tuple[float, float]:
    """Compute trailing ATR (price units) and realized log-return volatility from a bar window."""
    h = np.asarray(highs, dtype=np.float64)
    lo = np.asarray(lows, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    if len(c) < 2:
        tr = float(max(0.0, h[-1] - lo[-1])) if len(c) == 1 else 0.0
        return tr, 0.0
    prev_c = c[:-1]
    tr = np.maximum(
        h[1:] - lo[1:],
        np.maximum(np.abs(h[1:] - prev_c), np.abs(lo[1:] - prev_c)),
    )
    atr = float(np.nanmean(tr[-atr_window:])) if len(tr) else 0.0
    log_ret = np.log(np.clip(c[1:] / np.where(prev_c > 0.0, prev_c, np.nan), 1e-6, 1e6))
    rvol = float(np.nanstd(log_ret)) if len(log_ret) else 0.0
    return (
        atr if np.isfinite(atr) else 0.0,
        rvol if np.isfinite(rvol) else 0.0,
    )


def build_context_vector(
    *,
    ref_close: float,
    atr: float,
    rvol: float,
    notional: float = 0.0,
    adv: float | None = None,
    asset_class: str = "equity",
    quote: Mapping[str, Any] | None = None,
    l2: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Build the ``(CTX_DIM,)`` float32 context vector for a single order."""
    atr_pct = (_safe_float(atr) / ref_close) if ref_close > 0.0 else 0.0
    rvol_v = _safe_float(rvol)
    adv_v = _safe_float(adv, 0.0)
    notional_over_adv = (_safe_float(notional) / adv_v) if adv_v > 0.0 else 0.0
    ac = (asset_class or "equity").lower()
    is_crypto = 1.0 if ac == "crypto" else 0.0
    is_etf = 1.0 if ac == "etf" else 0.0

    if quote is not None:
        q_sp, q_imb, q_avail = extract_quote_features(
            quote.get("bid"),
            quote.get("ask"),
            quote.get("bid_size", quote.get("bs")),
            quote.get("ask_size", quote.get("as")),
        )
    else:
        q_sp, q_imb, q_avail = (0.0, 0.0, 0.0)

    if l2 is not None:
        l2_sp, l2_imb, l2_avail, l2_wmid, l2_t5, l2_dep = extract_l2_features(
            l2.get("bids"),
            l2.get("asks"),
            l2.get("spread_bps"),
            l2.get("imbalance"),
        )
    else:
        l2_sp, l2_imb, l2_avail, l2_wmid, l2_t5, l2_dep = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    vec = np.array(
        [
            atr_pct,
            rvol_v,
            notional_over_adv,
            is_crypto,
            is_etf,
            q_sp,
            q_imb,
            q_avail,
            l2_sp,
            l2_imb,
            l2_avail,
            l2_wmid,
            l2_t5,
            l2_dep,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass(frozen=True)
class MarketTransformerData:
    """In-memory training / evaluation dataset for Market Transformer.

    When ``window_idx`` is provided, ``bars`` and ``context`` store unique ``(asset, day)``
    windows once (shape ``(M, L, BAR_DIM)`` and ``(M, CTX_DIM)``) and each sample ``k in [0, N)``
    references ``bars[window_idx[k]]`` / ``context[window_idx[k]]``.
    """

    bars: np.ndarray  # (M, L, BAR_DIM) float32 (or float16)
    context: np.ndarray  # (M, CTX_DIM) float32
    side: np.ndarray  # (N,) int64 (0=buy, 1=sell)
    target: np.ndarray  # (N,) float32 next-session favorable-extreme % move
    decision_dates: np.ndarray  # (N,) datetime64[D]
    known_dates: np.ndarray  # (N,) datetime64[D]
    asset_ids: np.ndarray  # (N,) int64
    ref_closes: np.ndarray  # (N,) float64
    next_lows: np.ndarray  # (N,) float64
    next_highs: np.ndarray  # (N,) float64
    atrs: np.ndarray  # (N,) float64
    window_idx: np.ndarray | None = None  # (N,) int64 index into bars/context
    target_mode: str = "signed"

    def __len__(self) -> int:
        return int(len(self.target))

    def sample_window_idx(self, idx: np.ndarray | None = None) -> np.ndarray:
        """Return the ``(len(idx),)`` window index array into ``self.bars`` / ``self.context``."""
        if self.window_idx is not None:
            return self.window_idx if idx is None else self.window_idx[idx]
        if idx is None:
            return np.arange(len(self), dtype=np.int64)
        return np.asarray(idx, dtype=np.int64)

    def bars_for(self, idx: np.ndarray) -> np.ndarray:
        """Return bar windows for sample indices ``idx``."""
        return self.bars[self.sample_window_idx(idx)]

    def context_for(self, idx: np.ndarray) -> np.ndarray:
        """Return context vectors for sample indices ``idx``."""
        return self.context[self.sample_window_idx(idx)]

    def subset(self, idx: np.ndarray) -> MarketTransformerData:
        if self.window_idx is None:
            return MarketTransformerData(
                bars=self.bars[idx],
                context=self.context[idx],
                side=self.side[idx],
                target=self.target[idx],
                decision_dates=self.decision_dates[idx],
                known_dates=self.known_dates[idx],
                asset_ids=self.asset_ids[idx],
                ref_closes=self.ref_closes[idx],
                next_lows=self.next_lows[idx],
                next_highs=self.next_highs[idx],
                atrs=self.atrs[idx],
                window_idx=None,
                target_mode=self.target_mode,
            )
        sub_w = self.window_idx[idx]
        uniq_w, inv_w = np.unique(sub_w, return_inverse=True)
        return MarketTransformerData(
            bars=self.bars[uniq_w],
            context=self.context[uniq_w],
            side=self.side[idx],
            target=self.target[idx],
            decision_dates=self.decision_dates[idx],
            known_dates=self.known_dates[idx],
            asset_ids=self.asset_ids[idx],
            ref_closes=self.ref_closes[idx],
            next_lows=self.next_lows[idx],
            next_highs=self.next_highs[idx],
            atrs=self.atrs[idx],
            window_idx=inv_w.astype(np.int64),
            target_mode=self.target_mode,
        )


def _fit_scaler_chunked(
    arr: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    chunk_size: int = 16384,
) -> Scaler:
    """Streaming two-pass ``Scaler`` fit over leading axis without a full float64 copy."""
    feat_dim = int(arr.shape[-1])
    n_total = len(arr) if indices is None else len(indices)
    if n_total == 0:
        return Scaler(
            mean=np.zeros(feat_dim, dtype=np.float64),
            std=np.ones(feat_dim, dtype=np.float64),
        )

    counts = np.zeros(feat_dim, dtype=np.float64)
    sums = np.zeros(feat_dim, dtype=np.float64)
    for start in range(0, n_total, chunk_size):
        end = min(n_total, start + chunk_size)
        blk = arr[start:end] if indices is None else arr[indices[start:end]]
        flat = np.asarray(blk, dtype=np.float64).reshape(-1, feat_dim)
        fin = np.isfinite(flat)
        counts += fin.sum(axis=0)
        sums += np.where(fin, flat, 0.0).sum(axis=0)

    mean = np.divide(sums, counts, out=np.zeros(feat_dim, dtype=np.float64), where=counts > 0)
    mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)

    sq_diffs = np.zeros(feat_dim, dtype=np.float64)
    for start in range(0, n_total, chunk_size):
        end = min(n_total, start + chunk_size)
        blk = arr[start:end] if indices is None else arr[indices[start:end]]
        flat = np.asarray(blk, dtype=np.float64).reshape(-1, feat_dim)
        fin = np.isfinite(flat)
        diff = np.where(fin, flat - mean, 0.0)
        sq_diffs += (diff * diff).sum(axis=0)

    var = np.divide(sq_diffs, counts, out=np.zeros(feat_dim, dtype=np.float64), where=counts > 0)
    std = np.sqrt(np.maximum(0.0, var))
    std = np.where(np.isfinite(std) & (std > 0.0), std, 1.0)
    return Scaler(mean=mean, std=std)


@dataclass(frozen=True)
class BarContextScaler:
    """Standardizer for ``(bars, context)`` fit strictly on training-fold rows."""

    bar_scaler: Scaler
    ctx_scaler: Scaler

    @property
    def untrained_ctx_mask(self) -> np.ndarray:
        """Boolean mask of context columns that were constant-zero during training
        (``|mean| < 1e-12`` and fallback ``|std - 1.0| < 1e-12``), leaving ``ctx_proj``
        weights untrained."""
        mean = np.asarray(self.ctx_scaler.mean, dtype=np.float64)
        std = np.asarray(self.ctx_scaler.std, dtype=np.float64)
        return (np.abs(mean) < 1e-12) & (np.abs(std - 1.0) < 1e-12)

    @classmethod
    def fit(
        cls,
        bars: np.ndarray,
        context: np.ndarray,
        *,
        indices: np.ndarray | None = None,
        chunk_size: int = 16384,
    ) -> BarContextScaler:
        return cls(
            bar_scaler=_fit_scaler_chunked(bars, indices=indices, chunk_size=chunk_size),
            ctx_scaler=_fit_scaler_chunked(context, indices=indices, chunk_size=chunk_size),
        )

    def transform(self, bars: np.ndarray, context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = np.asarray(bars, dtype=np.float64)
        orig_shape = b.shape
        b_z = self.bar_scaler.transform(b.reshape(-1, orig_shape[-1])).reshape(orig_shape)
        c_z = self.ctx_scaler.transform(np.asarray(context, dtype=np.float64))
        mask = self.untrained_ctx_mask
        if np.any(mask):
            c_z = c_z.copy()
            c_z[..., mask] = 0.0
        return b_z.astype(np.float32), c_z.astype(np.float32)

    def to_torch_params(
        self, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(bar_mean, bar_std, ctx_mean, ctx_std)`` as float32 tensors on ``device``."""
        bar_mean = torch.as_tensor(self.bar_scaler.mean, dtype=torch.float32, device=device).view(
            1, 1, -1
        )
        bar_std = torch.as_tensor(self.bar_scaler.std, dtype=torch.float32, device=device).view(
            1, 1, -1
        )
        ctx_mean = torch.as_tensor(self.ctx_scaler.mean, dtype=torch.float32, device=device).view(
            1, -1
        )
        ctx_std = torch.as_tensor(self.ctx_scaler.std, dtype=torch.float32, device=device).view(
            1, -1
        )
        return bar_mean, bar_std, ctx_mean, ctx_std

    @staticmethod
    def scale_batch_torch(
        bars: torch.Tensor,
        context: torch.Tensor,
        bar_mean: torch.Tensor,
        bar_std: torch.Tensor,
        ctx_mean: torch.Tensor,
        ctx_std: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standardize one mini-batch in float32 on its current device (no CPU dataset copy)."""
        b = (bars.float() - bar_mean) / bar_std
        b = torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
        c = (context.float() - ctx_mean) / ctx_std
        c = torch.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
        untrained = (ctx_mean.abs() < 1e-12) & ((ctx_std - 1.0).abs() < 1e-12)
        c = torch.where(untrained, torch.zeros_like(c), c)
        return b, c

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            np.savez(
                f,
                bar_mean=self.bar_scaler.mean,
                bar_std=self.bar_scaler.std,
                ctx_mean=self.ctx_scaler.mean,
                ctx_std=self.ctx_scaler.std,
            )

    @classmethod
    def load(cls, path: Path) -> BarContextScaler:
        with np.load(path) as z:
            return cls(
                bar_scaler=Scaler(z["bar_mean"], z["bar_std"]),
                ctx_scaler=Scaler(z["ctx_mean"], z["ctx_std"]),
            )


class TorchMarketDataset(Dataset):
    """PyTorch dataset wrapper yielding ``(bars, context, side, target)`` tensors."""

    def __init__(
        self,
        bars: np.ndarray,
        context: np.ndarray,
        side: np.ndarray,
        target: np.ndarray,
        window_idx: np.ndarray | None = None,
    ) -> None:
        self.bars = torch.as_tensor(bars, dtype=torch.float32)
        self.context = torch.as_tensor(context, dtype=torch.float32)
        self.side = torch.as_tensor(side, dtype=torch.long)
        self.target = torch.as_tensor(target, dtype=torch.float32)
        self.window_idx = (
            torch.as_tensor(window_idx, dtype=torch.long) if window_idx is not None else None
        )

    def __len__(self) -> int:
        return int(self.target.shape[0])

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w = int(self.window_idx[idx].item()) if self.window_idx is not None else idx
        return self.bars[w], self.context[w], self.side[idx], self.target[idx]


def build_samples_from_bars(
    bars_df: pd.DataFrame,
    *,
    lookback_bars: int = 20,
    holdout: HoldoutCfg | None = None,
    filter_holdout: bool = True,
    target_clip: float | None = 0.25,
    target_mode: str = "signed",
    asset_classes: Mapping[int, str] | None = None,
    quote_lookup: Mapping[tuple[int, pd.Timestamp], Mapping[str, Any]] | None = None,
    l2_lookup: Mapping[tuple[int, pd.Timestamp], Mapping[str, Any]] | None = None,
) -> MarketTransformerData:
    """Build training samples from an OHLCV DataFrame.

    Expected columns in ``bars_df``: ``asset_id, date (or ts), open, high, low, close, volume``.
    Optional column: ``asset_class``.

    Unique ``(asset, day)`` bar/context windows are stored once in ``bars`` / ``context`` and
    paired with buy/sell samples via ``window_idx`` (avoiding 2x 3D tensor duplication).

    When ``holdout`` is provided:
    - If ``filter_holdout=True`` (default), rows whose ``decision_date`` or ``known_date`` falls
      in the sealed holdout (``>= holdout.start``) are excluded before returning, and
      ``check_training`` is enforced on the resulting dates.
    - If ``filter_holdout=False``, ``check_training`` is enforced directly (raising
      ``HoldoutError`` if any holdout row is present).
    """
    mode = str(target_mode).strip().lower()
    if mode not in ("favorable", "signed"):
        raise ValueError(f"invalid target_mode {target_mode!r}; expected 'favorable' or 'signed'")

    required = {"asset_id", "open", "high", "low", "close", "volume"}
    missing = required - set(bars_df.columns)
    if missing:
        raise ValueError(f"bars_df missing required columns: {sorted(missing)}")
    date_col = "date" if "date" in bars_df.columns else "ts" if "ts" in bars_df.columns else None
    if date_col is None:
        raise ValueError("bars_df must contain a 'date' or 'ts' column")

    df = bars_df.copy()
    df["_day"] = pd.to_datetime(df[date_col], utc=True).dt.tz_convert(None).dt.normalize()

    bars_list: list[np.ndarray] = []
    ctx_list: list[np.ndarray] = []
    w_idx_list: list[int] = []
    side_list: list[int] = []
    target_list: list[float] = []
    dec_list: list[np.datetime64] = []
    known_list: list[np.datetime64] = []
    aid_list: list[int] = []
    ref_list: list[float] = []
    low_list: list[float] = []
    high_list: list[float] = []
    atr_list: list[float] = []

    for aid, grp in df.groupby("asset_id", sort=True):
        aid_int = int(aid)
        g = grp.sort_values("_day").drop_duplicates(subset=["_day"], keep="last")
        n = len(g)
        if n <= lookback_bars:
            continue

        opens = g["open"].to_numpy(dtype=np.float64)
        highs = g["high"].to_numpy(dtype=np.float64)
        lows = g["low"].to_numpy(dtype=np.float64)
        closes = g["close"].to_numpy(dtype=np.float64)
        vols = g["volume"].to_numpy(dtype=np.float64)
        days = g["_day"].to_numpy(dtype="datetime64[D]")
        ts_index = list(g["_day"])

        ac = "equity"
        if asset_classes and aid_int in asset_classes:
            ac = asset_classes[aid_int]
        elif "asset_class" in g.columns and pd.notna(g["asset_class"].iloc[-1]):
            ac = str(g["asset_class"].iloc[-1])

        # Precompute unadjusted split jumps (>45% overnight close jump) across all bars
        # for equities/ETFs so any jump inside the full lookback_bars window or target bar
        # is filtered out in O(1) per bar (D-090 / Wave 4).
        check_splits = ac.lower() in ("equity", "etf")
        jump_cs: np.ndarray | None = None
        if check_splits:
            jumps = np.zeros(n, dtype=np.int64)
            prev_c_arr = closes[:-1]
            curr_c_arr = closes[1:]
            valid_pair = np.isfinite(prev_c_arr) & (prev_c_arr > 0.0) & np.isfinite(curr_c_arr)
            rel_jump = np.zeros(n - 1, dtype=np.float64)
            np.divide(curr_c_arr, prev_c_arr, out=rel_jump, where=valid_pair)
            jumps[1:] = (valid_pair & (np.abs(rel_jump - 1.0) > 0.45)).astype(np.int64)
            jump_cs = np.cumsum(jumps)

        for i in range(lookback_bars - 1, n - 1):
            ref_close = float(closes[i])
            next_low = float(lows[i + 1])
            next_high = float(highs[i + 1])
            if not (
                np.isfinite(ref_close)
                and ref_close > 0.0
                and np.isfinite(next_low)
                and next_low > 0.0
                and np.isfinite(next_high)
                and next_high >= next_low
            ):
                continue

            start = i - lookback_bars + 1
            if jump_cs is not None:
                lo_idx = max(1, start)
                if int(jump_cs[i + 1] - jump_cs[lo_idx - 1]) > 0:
                    continue

            dec_day = days[i]
            known_day = days[i + 1]
            if holdout is not None and filter_holdout:
                if bool(in_holdout(np.array([dec_day]), holdout)[0]) or bool(
                    in_holdout(np.array([known_day]), holdout)[0]
                ):
                    continue

            prev_c = float(closes[start - 1]) if start > 0 else None
            bar_win = compute_bar_window_features(
                opens[start : i + 1],
                highs[start : i + 1],
                lows[start : i + 1],
                closes[start : i + 1],
                vols[start : i + 1],
                prev_close=prev_c,
            )
            atr, rvol = compute_atr_and_rvol(
                highs[start : i + 1],
                lows[start : i + 1],
                closes[start : i + 1],
            )
            dollar_vols = closes[start : i + 1] * np.maximum(0.0, vols[start : i + 1])
            adv = float(np.nanmean(dollar_vols)) if len(dollar_vols) else 0.0

            key = (aid_int, ts_index[i])
            q_rec = quote_lookup.get(key) if quote_lookup else None
            l2_rec = l2_lookup.get(key) if l2_lookup else None

            ctx = build_context_vector(
                ref_close=ref_close,
                atr=atr,
                rvol=rvol,
                notional=0.0,
                adv=adv,
                asset_class=ac,
                quote=q_rec,
                l2=l2_rec,
            )

            if mode == "favorable":
                buy_move = max(0.0, (ref_close - next_low) / ref_close)
                sell_move = max(0.0, (next_high - ref_close) / ref_close)
                if target_clip is not None:
                    c_lim = float(target_clip)
                    buy_move = float(np.clip(buy_move, 0.0, c_lim))
                    sell_move = float(np.clip(sell_move, 0.0, c_lim))
            else:
                buy_move = (next_low - ref_close) / ref_close
                sell_move = (next_high - ref_close) / ref_close
                if target_clip is not None:
                    c_lim = float(target_clip)
                    buy_move = float(np.clip(buy_move, -c_lim, c_lim))
                    sell_move = float(np.clip(sell_move, -c_lim, c_lim))

            # Store each unique (asset, day) window once and pair with both sides via window_idx.
            w_id = len(bars_list)
            bars_list.append(bar_win)
            ctx_list.append(ctx)

            for side_int, move in ((0, buy_move), (1, sell_move)):
                w_idx_list.append(w_id)
                side_list.append(side_int)
                target_list.append(float(move))
                dec_list.append(dec_day)
                known_list.append(known_day)
                aid_list.append(aid_int)
                ref_list.append(ref_close)
                low_list.append(next_low)
                high_list.append(next_high)
                atr_list.append(atr)

    if not bars_list:
        empty_d = np.array([], dtype="datetime64[D]")
        return MarketTransformerData(
            bars=np.zeros((0, lookback_bars, BAR_DIM), dtype=np.float32),
            context=np.zeros((0, CTX_DIM), dtype=np.float32),
            side=np.zeros((0,), dtype=np.int64),
            target=np.zeros((0,), dtype=np.float32),
            decision_dates=empty_d,
            known_dates=empty_d,
            asset_ids=np.zeros((0,), dtype=np.int64),
            ref_closes=np.zeros((0,), dtype=np.float64),
            next_lows=np.zeros((0,), dtype=np.float64),
            next_highs=np.zeros((0,), dtype=np.float64),
            atrs=np.zeros((0,), dtype=np.float64),
            window_idx=np.zeros((0,), dtype=np.int64),
            target_mode=mode,
        )

    dec_arr = np.array(dec_list, dtype="datetime64[D]")
    known_arr = np.array(known_list, dtype="datetime64[D]")
    if holdout is not None:
        check_training(dec_arr, holdout)
        check_training(known_arr, holdout)

    return MarketTransformerData(
        bars=np.stack(bars_list, axis=0).astype(np.float32, copy=False),
        context=np.stack(ctx_list, axis=0).astype(np.float32, copy=False),
        side=np.array(side_list, dtype=np.int64),
        target=np.array(target_list, dtype=np.float32),
        decision_dates=dec_arr,
        known_dates=known_arr,
        asset_ids=np.array(aid_list, dtype=np.int64),
        ref_closes=np.array(ref_list, dtype=np.float64),
        next_lows=np.array(low_list, dtype=np.float64),
        next_highs=np.array(high_list, dtype=np.float64),
        atrs=np.array(atr_list, dtype=np.float64),
        window_idx=np.array(w_idx_list, dtype=np.int64),
        target_mode=mode,
    )


def load_latest_crypto_l2(
    conn: psycopg.Connection,
    asset_id: int,
    asof: datetime,
) -> dict[str, Any] | None:
    """Load the latest PIT crypto L2 snapshot (strictly ``released_at <= asof``)."""
    row = conn.execute(
        """SELECT bids, asks, spread_bps, imbalance, ts, released_at
           FROM raw_crypto_l2
           WHERE asset_id = %s AND released_at <= %s
           ORDER BY ts DESC
           LIMIT 1""",
        (int(asset_id), asof),
    ).fetchone()
    if row is None:
        return None
    return {
        "bids": row[0],
        "asks": row[1],
        "spread_bps": row[2],
        "imbalance": row[3],
        "ts": row[4],
        "released_at": row[5],
    }


_DEFAULT_SOURCE_PRIORITY: tuple[str, ...] = ("alpaca_succ", "alpaca", "yfinance", "coingecko")


def load_recent_bars_from_db(
    conn: psycopg.Connection,
    asset_id: int,
    asof: datetime,
    lookback_bars: int,
    *,
    source_priority: Sequence[str] | None = None,
    exclude_sources: Sequence[tuple[str, str]] = (),
) -> pd.DataFrame:
    """Load the most recent ``lookback_bars + 1`` daily bars strictly known by ``asof``."""
    prio = list(source_priority) if source_priority else list(_DEFAULT_SOURCE_PRIORITY)
    ex_sks = [sk for sk, _ in exclude_sources]
    ex_srcs = [src for _, src in exclude_sources]
    rows = conn.execute(
        """SELECT ts, open, high, low, close, volume
           FROM (
               SELECT DISTINCT ON (date_trunc('day', p.ts AT TIME ZONE 'UTC'))
                      p.ts, p.open, p.high, p.low, p.close, p.volume
               FROM raw_prices p
               JOIN assets a USING (asset_id)
               WHERE p.asset_id = %s AND p.timeframe = '1d' AND p.released_at <= %s
                 AND NOT EXISTS (
                     SELECT 1 FROM unnest(%s::text[], %s::text[]) AS ex(sk, src)
                     WHERE ex.sk = a.security_key AND ex.src = p.source
                 )
               ORDER BY date_trunc('day', p.ts AT TIME ZONE 'UTC') DESC,
                        COALESCE(array_position(%s::text[], p.source), 999) ASC,
                        p.released_at DESC
               LIMIT %s
           ) sub
           ORDER BY ts ASC""",
        (int(asset_id), asof, ex_sks, ex_srcs, prio, int(lookback_bars) + 1),
    ).fetchall()
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])


def load_training_bars_from_db(
    conn: psycopg.Connection,
    *,
    holdout: HoldoutCfg,
    start_date: str = "2016-01-01",
    asset_classes: Sequence[str] = ("equity", "etf", "crypto"),
    source_priority: Sequence[str] | None = None,
    exclude_sources: Sequence[tuple[str, str]] = (),
) -> pd.DataFrame:
    """Load historical daily bars strictly before ``holdout.start`` for Stage 1 training."""
    prio = list(source_priority) if source_priority else list(_DEFAULT_SOURCE_PRIORITY)
    ex_sks = [sk for sk, _ in exclude_sources]
    ex_srcs = [src for _, src in exclude_sources]
    rows = conn.execute(
        """SELECT DISTINCT ON (p.asset_id, date_trunc('day', p.ts AT TIME ZONE 'UTC'))
                  p.asset_id, a.asset_class, p.ts, p.open, p.high, p.low, p.close, p.volume
           FROM raw_prices p
           JOIN assets a USING (asset_id)
           WHERE p.timeframe = '1d'
             AND a.asset_class = ANY(%s)
             AND p.ts >= %s::timestamptz
             AND p.released_at < %s::timestamptz
             AND NOT EXISTS (
                 SELECT 1 FROM unnest(%s::text[], %s::text[]) AS ex(sk, src)
                 WHERE ex.sk = a.security_key AND ex.src = p.source
             )
           ORDER BY p.asset_id,
                    date_trunc('day', p.ts AT TIME ZONE 'UTC'),
                    COALESCE(array_position(%s::text[], p.source), 999) ASC,
                    p.released_at DESC""",
        (
            list(asset_classes),
            start_date,
            f"{holdout.start.isoformat()}T00:00:00+00:00",
            ex_sks,
            ex_srcs,
            prio,
        ),
    ).fetchall()
    return pd.DataFrame(
        rows,
        columns=["asset_id", "asset_class", "ts", "open", "high", "low", "close", "volume"],
    )
