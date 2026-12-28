"""Strictly causal Option B dataset & memory-mapped tensor cache builder for EXP-030 & EXP-032.

Constructs the synchronized XNYS 1-minute RTH decision grid (``09:31 ET``..``15:55 ET``,
``12:55 ET`` on early closes) across ``2020-01-02..2026-12-24`` (EXP-032) or
``2022-01-03..2026-12-24`` (EXP-030) with:
- 48-channel causal candle features (T-FFD, prior-session bipower diurnal U-shape, db4 MODWT,
  FDispEn, rSig Levy area, Hayashi-Yoshida cross-asset corr, 11-sector Bures-Wasserstein
  velocity & Absorption Ratio, basis z-score, VIX1D freeze-guarded term structure, FCIX,
  LETF EOD rebalance flow, Abdi-Ranaldo EDGE spread, countdown clocks)
- Tier C intraday decaying VCRB/PoC Bid/Ask liquidity walls, 10-level synthetic LOB frames,
  and bar-derived Lee-Ready order-flow event sequences
- Read-only ``pm_bridge`` PIT joins (``released_at <= T`` and ``scored_at <= T``) from
  ``public.{articles, article_relevance, article_digest, regime, raw_macro, index_membership,
  meta_scores}`` plus ``portfolio_manager/v2`` audited PIT ``articles.parquet``
  (``known_time <= T``) and ``membership_intervals.parquet``
- Multi-year survivorship-free 500-stock S&P 500 1m cross-sectional panel (memory-mapped float16)
  with deterministic causal dynamic slot reuse, 24-bar swap cooldown, and year-by-year streaming
- 15:55 ET / 12:55 ET-capped Volatility-Floored Triple-Barrier Labels, 15m trajectories,
  TLOB spread-clearing labels, and AFML concurrency uniqueness weights.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import ndtr

from dt.collect.alpaca_sip_iex import L1_EVENT_CODES
from dt.common.calendar import IntradaySessionCalendar
from dt.common.config import DtSettings, Exp030BackfillCfg, Exp032BackfillCfg, load_settings
from dt.common.paths import dt_path, visible_files
from dt.db.conn import connect_readonly, is_db_reachable
from dt.db.pm_bridge import encode_news_digest_embedding
from dt.features.sp_complex import (
    compute_abdi_ranaldo_edge_spread,
    compute_countdown_clocks,
    compute_es_spy_basis_zscore,
    compute_letf_rebalance_flow,
    compute_vix1d_term_structure,
)
from dt.features.stationarity import (
    apply_tffd_causal,
    causal_modwt_db4,
    diurnal_bipower_normalize,
)
from dt.labels.stoikov_tbl import (
    compute_concurrency_uniqueness,
    compute_spread_clearing_labels,
    ewma_volatility_1m,
)

_EPS = 1e-9
_POS_TITLE_WORDS = frozenset(
    {
        "beat",
        "beats",
        "raise",
        "raises",
        "upgrade",
        "upgrades",
        "surge",
        "record",
        "growth",
        "buyback",
        "dividend",
        "approval",
        "gain",
        "gains",
        "strong",
    }
)
_NEG_TITLE_WORDS = frozenset(
    {
        "miss",
        "misses",
        "cut",
        "cuts",
        "downgrade",
        "downgrades",
        "drop",
        "plunge",
        "default",
        "impairment",
        "layoff",
        "layoffs",
        "probe",
        "lawsuit",
        "weak",
        "loss",
        "losses",
        "halt",
    }
)
_WORD_RE = re.compile(r"[a-zA-Z0-9_.-]{2,}")


@dataclass(frozen=True)
class ChronologicalSplitMasks:
    """Chronological development, internal Graphormer selection, and strict OOS masks."""

    dev_mask: np.ndarray  # <= dev_end_date (2026-09-30) and t1_utc <= dev_cutoff
    rl_train_mask: np.ndarray  # OOF bars strictly before val_start_date (purged)
    rl_val_mask: np.ndarray  # OOF bars in [val_start_date .. dev_end_date]
    oos_mask: np.ndarray  # >= oos_start_date (2026-10-01 .. 2026-12-24)


@dataclass(frozen=True)
class SlotSegment:
    """Causal half-open bar interval ``[bar_lo, bar_hi)`` during which ``ticker`` owns ``slot``."""

    slot: int
    ticker: str
    bar_lo: int
    bar_hi: int
    active_lo: int  # >= bar_lo; equals min(bar_hi, bar_lo + cooldown) when slot is recycled
    is_recycled: bool


@dataclass(frozen=True)
class DynamicSlotSchedule:
    """Zero-lookahead S&P 500 constituent -> slot ``0..max_stocks-1`` schedule."""

    n_slots: int
    swap_cooldown_bars: int
    segments: tuple[SlotSegment, ...]


class IntradayDatasetCache:
    """Memory-efficient in-RAM + memmap intraday tensor cache for dual-GPU training."""

    def __init__(self, cache_dir: Path, *, preload_ram: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.meta: dict[str, Any] = json.loads(
            (self.cache_dir / "meta.json").read_text(encoding="utf-8")
        )
        self.n_bars: int = int(self.meta["n_bars"])
        self.n_sp500_bars: int = int(
            self.meta.get("n_sp500_bars", self.meta.get("n_2026_bars", 0))
        )
        self.idx_sp500_start: int = int(
            self.meta.get("idx_sp500_start", self.meta.get("idx_2026_start", self.n_bars))
        )
        # Backward-compatible EXP-030 attribute aliases
        self.n_2026_bars: int = self.n_sp500_bars
        self.idx_2026_start: int = self.idx_sp500_start
        self.n_sp500: int = int(self.meta["n_sp500"])
        self.n_etf_panel: int = int(self.meta["n_etf_panel"])

        mmap_mode = None if preload_ram else "r"
        self.t0_epoch_s: np.ndarray = np.load(
            self.cache_dir / "t0_epoch_s.npy", mmap_mode=mmap_mode
        )
        self.t1_epoch_s: np.ndarray = np.load(
            self.cache_dir / "t1_epoch_s.npy", mmap_mode=mmap_mode
        )
        self.session_ids: np.ndarray = np.load(
            self.cache_dir / "session_ids.npy", mmap_mode=mmap_mode
        )
        self.spy_ohlcv: np.ndarray = np.load(
            self.cache_dir / "spy_ohlcv.npy", mmap_mode=mmap_mode
        )  # (T, 7): open, high, low, close, volume, bid_px, ask_px
        self.master_feats: np.ndarray = np.load(
            self.cache_dir / "master_feats.npy", mmap_mode=mmap_mode
        )  # (T, 48) float32
        self.macro_states: np.ndarray = np.load(
            self.cache_dir / "macro_states.npy", mmap_mode=mmap_mode
        )  # (T, 24) float32
        self.bid_walls: np.ndarray = np.load(
            self.cache_dir / "bid_walls.npy", mmap_mode=mmap_mode
        )  # (T, 5, 8) float32
        self.ask_walls: np.ndarray = np.load(
            self.cache_dir / "ask_walls.npy", mmap_mode=mmap_mode
        )  # (T, 5, 8) float32
        self.lob_frames: np.ndarray = np.load(
            self.cache_dir / "lob_frames.npy", mmap_mode=mmap_mode
        )  # (T, 40) float32
        self.bar_event_types: np.ndarray = np.load(
            self.cache_dir / "bar_event_types.npy", mmap_mode=mmap_mode
        )  # (T, 4) uint8
        self.bar_event_cont: np.ndarray = np.load(
            self.cache_dir / "bar_event_cont.npy", mmap_mode=mmap_mode
        )  # (T, 4, 5) float32
        self.slow_stats: np.ndarray = np.load(
            self.cache_dir / "slow_stats.npy", mmap_mode=mmap_mode
        )  # (T, 12) float32

        self.unique_news_embs: np.ndarray = np.load(
            self.cache_dir / "unique_news_embs.npy", mmap_mode=mmap_mode
        )  # (N_ev + 1, 64) float32 (row 0 = zero padding)
        self.news_event_idx: np.ndarray = np.load(
            self.cache_dir / "news_event_idx.npy", mmap_mode=mmap_mode
        )  # (T, 8) int32 (-1 if empty)
        self.news_dt_sec: np.ndarray = np.load(
            self.cache_dir / "news_dt_sec.npy", mmap_mode=mmap_mode
        )  # (T, 8) float32

        self.etf_panel: np.ndarray = np.load(
            self.cache_dir / "etf_panel.npy", mmap_mode=mmap_mode
        )  # (T, N_etf, 10) float16

        # 500-stock S&P 500 cross-section kept memory-mapped on disk for multi-process sharing
        if self.n_sp500_bars > 0 and self.n_sp500 > 0:
            panel_mmap = (
                self.cache_dir / "sp500_panel.mmap"
                if (self.cache_dir / "sp500_panel.mmap").exists()
                else self.cache_dir / "sp500_panel_2026.mmap"
            )
            mask_mmap = (
                self.cache_dir / "sp500_mask.mmap"
                if (self.cache_dir / "sp500_mask.mmap").exists()
                else self.cache_dir / "sp500_mask_2026.mmap"
            )
            weights_mmap = (
                self.cache_dir / "sp500_weights.mmap"
                if (self.cache_dir / "sp500_weights.mmap").exists()
                else self.cache_dir / "sp500_weights_2026.mmap"
            )
            priors_mmap = (
                self.cache_dir / "sp500_priors.mmap"
                if (self.cache_dir / "sp500_priors.mmap").exists()
                else self.cache_dir / "sp500_priors_2026.mmap"
            )
            self.sp500_panel: np.ndarray | None = np.memmap(
                panel_mmap,
                dtype=np.float16,
                mode="r",
                shape=(self.n_sp500_bars, self.n_sp500, 10),
            )
            self.sp500_mask: np.ndarray | None = np.memmap(
                mask_mmap,
                dtype=np.bool_,
                mode="r",
                shape=(self.n_sp500_bars, self.n_sp500),
            )
            self.sp500_weights: np.ndarray | None = np.memmap(
                weights_mmap,
                dtype=np.float32,
                mode="r",
                shape=(self.n_sp500_bars, self.n_sp500),
            )
            self.sp500_priors: np.ndarray | None = np.memmap(
                priors_mmap,
                dtype=np.float16,
                mode="r",
                shape=(self.n_sp500_bars, self.n_sp500, 3),
            )
        else:
            self.sp500_panel = None
            self.sp500_mask = None
            self.sp500_weights = None
            self.sp500_priors = None

        # Backward-compatible EXP-030 attribute aliases
        self.sp500_panel_2026 = self.sp500_panel
        self.sp500_mask_2026 = self.sp500_mask
        self.sp500_weights_2026 = self.sp500_weights
        self.sp500_priors_2026 = self.sp500_priors

        # Labels & targets
        self.tbl_labels: np.ndarray = np.load(
            self.cache_dir / "tbl_labels.npy", mmap_mode=mmap_mode
        )  # (T,) int64 in {0, 1, 2}
        self.tbl_realized_ret: np.ndarray = np.load(
            self.cache_dir / "tbl_realized_ret.npy", mmap_mode=mmap_mode
        )  # (T,) float32
        self.uniqueness_weights: np.ndarray = np.load(
            self.cache_dir / "uniqueness_weights.npy", mmap_mode=mmap_mode
        )  # (T,) float32
        self.sweep_labels: np.ndarray = np.load(
            self.cache_dir / "sweep_labels.npy", mmap_mode=mmap_mode
        )  # (T,) float32 in {0.0, 1.0}
        self.tlob_labels: np.ndarray = np.load(
            self.cache_dir / "tlob_labels.npy", mmap_mode=mmap_mode
        )  # (T,) int64 in {0, 1, 2}
        self.fwd_1m_rets_15: np.ndarray = np.load(
            self.cache_dir / "fwd_1m_rets_15.npy", mmap_mode=mmap_mode
        )  # (T, 15) float32
        self.fwd_cum_ticks_15: np.ndarray = np.load(
            self.cache_dir / "fwd_cum_ticks_15.npy", mmap_mode=mmap_mode
        )  # (T, 15) float32

    def timestamps_utc(self) -> list[datetime]:
        return [datetime.fromtimestamp(float(s), tz=UTC) for s in self.t0_epoch_s]

    def label_end_utc(self) -> list[datetime]:
        return [datetime.fromtimestamp(float(s), tz=UTC) for s in self.t1_epoch_s]

    def chronological_splits(
        self,
        *,
        dev_end_date: str = "2026-09-30",
        val_start_date: str = "2026-04-01",
        oos_start_date: str = "2026-10-01",
        purge_minutes: int = 30,
        embargo_minutes: int = 60,
    ) -> ChronologicalSplitMasks:
        dev_end_d = date.fromisoformat(dev_end_date)
        val_start_d = date.fromisoformat(val_start_date)
        oos_start_d = date.fromisoformat(oos_start_date)

        dev_cutoff_utc = datetime(
            dev_end_d.year, dev_end_d.month, dev_end_d.day, 23, 59, 59, tzinfo=UTC
        ).timestamp()
        val_start_utc = datetime(
            val_start_d.year, val_start_d.month, val_start_d.day, 0, 0, 0, tzinfo=UTC
        ).timestamp()
        oos_start_utc = datetime(
            oos_start_d.year, oos_start_d.month, oos_start_d.day, 0, 0, 0, tzinfo=UTC
        ).timestamp()

        purge_sec = float(purge_minutes) * 60.0
        embargo_sec = float(embargo_minutes) * 60.0

        dev_mask = (self.t0_epoch_s <= dev_cutoff_utc) & (
            self.t1_epoch_s <= oos_start_utc - purge_sec
        )
        oos_mask = self.t0_epoch_s >= max(oos_start_utc, dev_cutoff_utc + embargo_sec - 86400.0)
        oos_mask = oos_mask & (self.t0_epoch_s >= oos_start_utc)

        rl_train_mask = dev_mask & (self.t0_epoch_s < val_start_utc) & (
            self.t1_epoch_s <= val_start_utc - purge_sec
        )
        rl_val_mask = dev_mask & (self.t0_epoch_s >= val_start_utc)
        return ChronologicalSplitMasks(
            dev_mask=dev_mask,
            rl_train_mask=rl_train_mask,
            rl_val_mask=rl_val_mask,
            oos_mask=oos_mask,
        )

    def slice_window_batch(
        self,
        mat: np.ndarray,
        indices: np.ndarray,
        seq_len: int,
        n_cols: int | None = None,
    ) -> np.ndarray:
        """Vectorized causal left-padded sliding window gather ``(B, seq_len, C)``."""
        idx = np.asarray(indices, dtype=np.int64)
        offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)[None, :]  # (1, L)
        pos = idx[:, None] + offsets  # (B, L)
        valid = pos >= 0
        safe_pos = np.maximum(pos, 0)
        src = mat if n_cols is None else mat[:, :n_cols]
        gathered = src[safe_pos].astype(np.float32, copy=True)
        if not np.all(valid):
            gathered[~valid] = 0.0
        return gathered

    def get_mbo_batch(
        self, indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gather causal 128-event ring buffers + 12 slow stats for ``#1 MBOFusion``."""
        idx = np.asarray(indices, dtype=np.int64)
        # 32 trailing bars x 4 events/bar = 128 atomic events
        offsets = np.arange(-31, 1, dtype=np.int64)[None, :]
        pos = idx[:, None] + offsets
        valid = pos >= 0
        safe_pos = np.maximum(pos, 0)

        ev_t = self.bar_event_types[safe_pos].astype(np.int64, copy=True)  # (B, 32, 4)
        ev_c = self.bar_event_cont[safe_pos].astype(np.float32, copy=True)  # (B, 32, 4, 5)
        if not np.all(valid):
            ev_t[~valid] = L1_EVENT_CODES["Neutral_Trade"]
            ev_c[~valid] = 0.0
        bsz = len(idx)
        return (
            ev_t.reshape(bsz, 128),
            ev_c.reshape(bsz, 128, 5),
            self.slow_stats[idx].astype(np.float32, copy=False),
        )

    def get_tlob_batch(self, indices: np.ndarray, seq_len: int = 128) -> np.ndarray:
        """Gather causal ``(B, 128, 40)`` 10-level LOB history for ``#2 TLOB``."""
        return self.slice_window_batch(self.lob_frames, indices, seq_len)

    def get_cgcma_batch(
        self, indices: np.ndarray, bar_seq_len: int = 32, bar_feat_dim: int = 24
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gather causal bars + PIT news embeddings, lags, and validity mask for ``#9 CGCMA``."""
        idx = np.asarray(indices, dtype=np.int64)
        bars = self.slice_window_batch(self.master_feats, idx, bar_seq_len, bar_feat_dim)
        ev_idx = self.news_event_idx[idx]  # (B, M)
        valid = ev_idx >= 0
        # Row 0 of unique_news_embs is the zero pad vector; real events sit at ev_idx + 1
        lookup = np.where(valid, ev_idx + 1, 0)
        embs = self.unique_news_embs[lookup].astype(np.float32, copy=False)
        lags = np.where(valid, self.news_dt_sec[idx], 0.0).astype(np.float32)
        return bars, embs, lags, valid

    def get_deltalag_batch(
        self,
        indices: np.ndarray,
        lookback_bars: int = 24,
        *,
        force_full_width: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gather causal ``(B, N, 24, 10)`` constituent lead-lag batch for ``#3 DeltaLag``.

        Automatically uses compact ``N = n_etf_panel`` (21 ETFs/sectors) when the entire
        minibatch lies prior to 2026 (unless ``force_full_width=True``), and full ``N = 500``
        S&P 500 constituents on 2026 minibatches.
        """
        idx = np.asarray(indices, dtype=np.int64)
        bsz = len(idx)
        has_sp500 = (
            self.sp500_panel is not None
            and self.n_sp500_bars > 0
            and bool(np.any(idx >= self.idx_sp500_start))
        )

        if not has_sp500 and not force_full_width:
            # Fast compact 21-ETF/sector cross-section for pre-SP500 minibatches
            offsets = np.arange(-lookback_bars + 1, 1, dtype=np.int64)[None, :]
            pos = idx[:, None] + offsets
            valid = pos >= 0
            safe_pos = np.maximum(pos, 0)
            # (B, T_lb, N_etf, 10) -> transpose to (B, N_etf, T_lb, 10)
            seg = self.etf_panel[safe_pos].astype(np.float32)
            if not np.all(valid):
                seg[~valid] = 0.0
            panel = np.transpose(seg, (0, 2, 1, 3)).copy()
            n_etf = self.n_etf_panel
            mask = np.ones((bsz, n_etf), dtype=bool)
            weights = np.full((bsz, n_etf), 1.0 / float(max(n_etf, 1)), dtype=np.float32)
            # Give SPY/IVV/VOO higher cap weight in ETF mode so mega-cap ripple semantics hold
            if n_etf >= 4:
                weights[:, 0] = 0.25
                weights[:, 1:4] = 0.10
                weights[:, 4:] = 0.45 / float(max(n_etf - 4, 1))
            priors = np.zeros((bsz, n_etf, 3), dtype=np.float32)
            return panel, weights, priors, mask

        n_full = max(self.n_sp500, self.n_etf_panel)
        panel = np.zeros((bsz, n_full, lookback_bars, 10), dtype=np.float32)
        mask = np.zeros((bsz, n_full), dtype=bool)
        weights = np.zeros((bsz, n_full), dtype=np.float32)
        priors = np.zeros((bsz, n_full, 3), dtype=np.float32)

        for b_i, g_idx in enumerate(idx):
            if (
                self.sp500_panel is not None
                and self.sp500_mask is not None
                and self.sp500_weights is not None
                and self.sp500_priors is not None
                and g_idx >= self.idx_sp500_start
            ):
                rel = int(g_idx - self.idx_sp500_start)
                lo = max(0, rel - lookback_bars + 1)
                seg_sp = np.asarray(self.sp500_panel[lo : rel + 1], dtype=np.float32)
                m = seg_sp.shape[0]
                panel[b_i, : self.n_sp500, lookback_bars - m :, :] = np.transpose(
                    seg_sp, (1, 0, 2)
                )
                mk = np.asarray(self.sp500_mask[rel], dtype=bool)
                # Ensure at least 2 valid stocks so Top-K attention never degenerates
                if int(mk.sum()) >= 2:
                    mask[b_i, : self.n_sp500] = mk
                    weights[b_i, : self.n_sp500] = np.asarray(
                        self.sp500_weights[rel], dtype=np.float32
                    )
                    priors[b_i, : self.n_sp500, :] = np.asarray(
                        self.sp500_priors[rel], dtype=np.float32
                    )
                    continue

            # Fallback inside a boundary batch: populate slots 0..n_etf_panel-1
            lo_e = max(0, int(g_idx) - lookback_bars + 1)
            seg_e = np.asarray(self.etf_panel[lo_e : int(g_idx) + 1], dtype=np.float32)
            m_e = seg_e.shape[0]
            panel[b_i, : self.n_etf_panel, lookback_bars - m_e :, :] = np.transpose(
                seg_e, (1, 0, 2)
            )
            mask[b_i, : self.n_etf_panel] = True
            weights[b_i, : self.n_etf_panel] = 1.0 / float(max(self.n_etf_panel, 1))

        return panel, weights, priors, mask


# ------------------------------------------------------------------ vectorized causal math
def _vec_rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    prefix = min(window - 1, n)
    for t in range(prefix):
        out[t] = float(np.std(arr[: t + 1]))
    if n >= window:
        wins = sliding_window_view(arr, window)
        out[window - 1 :] = np.std(wins, axis=-1)
    return out


def _vec_rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    cs = np.cumsum(arr)
    idx = np.arange(n, dtype=np.int64)
    starts = np.maximum(0, idx - window + 1)
    prev = np.where(starts > 0, cs[np.maximum(starts - 1, 0)], 0.0)
    counts = (idx - starts + 1).astype(np.float64)
    return (cs - prev) / counts


def _vec_rolling_slope(x: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out
    prefix = min(window - 1, n)
    for t in range(1, prefix):
        seg = arr[: t + 1]
        m = len(seg)
        idx = np.arange(m, dtype=np.float64)
        idx_c = idx - np.mean(idx)
        denom = float(np.dot(idx_c, idx_c))
        if denom > _EPS:
            out[t] = float(np.dot(idx_c, seg - np.mean(seg)) / denom)
    if n >= window:
        wins = sliding_window_view(arr, window)  # (n - window + 1, window)
        idx = np.arange(window, dtype=np.float64)
        idx_c = idx - np.mean(idx)
        denom = float(np.dot(idx_c, idx_c))
        if denom > _EPS:
            out[window - 1 :] = (wins @ idx_c) / denom
    return out


def _vec_rolling_corr(a: np.ndarray, b: np.ndarray, window: int = 30) -> np.ndarray:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    n = len(xa)
    out = np.zeros(n, dtype=np.float64)
    if n < 3:
        return out
    prefix = min(window - 1, n)
    for t in range(2, prefix):
        sa = xa[: t + 1] - np.mean(xa[: t + 1])
        sb = xb[: t + 1] - np.mean(xb[: t + 1])
        da = float(np.dot(sa, sa))
        db = float(np.dot(sb, sb))
        if da > 1e-16 and db > 1e-16:
            out[t] = float(np.clip(np.dot(sa, sb) / math.sqrt(da * db), -1.0, 1.0))
    if n >= window:
        wa = sliding_window_view(xa, window)
        wb = sliding_window_view(xb, window)
        ca = wa - np.mean(wa, axis=-1, keepdims=True)
        cb = wb - np.mean(wb, axis=-1, keepdims=True)
        num = np.sum(ca * cb, axis=-1)
        den = np.sqrt(np.maximum(np.sum(ca * ca, axis=-1) * np.sum(cb * cb, axis=-1), 1e-24))
        valid = den > 1e-13
        corr = np.zeros(len(num), dtype=np.float64)
        corr[valid] = np.clip(num[valid] / den[valid], -1.0, 1.0)
        out[window - 1 :] = corr
    return out


def _vec_causal_fdispen(
    series: np.ndarray,
    *,
    window: int = 30,
    classes: int = 6,
    emb_dim: int = 2,
) -> np.ndarray:
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out

    max_patterns = classes if emb_dim < 2 else (2 * classes - 1) ** (emb_dim - 1)
    denom = math.log(max(max_patterns, 2))
    base = 2 * classes - 1

    # Short prefix (< window)
    prefix = min(window - 1, n)
    for t in range(max(emb_dim, 2), prefix):
        seg = x[: t + 1]
        sd = float(np.std(seg))
        if sd < 1e-12:
            continue
        u = ndtr((seg - float(np.mean(seg))) / sd)
        z = np.clip(np.floor(classes * u + 0.5).astype(np.int64), 1, classes)
        diffs = np.diff(z) + (classes - 1)
        n_pat = len(z) - emb_dim + 1
        codes = np.zeros(n_pat, dtype=np.int64)
        for k in range(emb_dim - 1):
            codes = codes * base + diffs[k : k + n_pat]
        _, counts = np.unique(codes, return_counts=True)
        probs = counts.astype(np.float64) / float(np.sum(counts))
        ent = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        out[t] = float(np.clip(ent / denom, 0.0, 1.0))

    if n >= window:
        wins = sliding_window_view(x, window)  # (M, W)
        chunk = 32768
        for start in range(0, len(wins), chunk):
            w_c = wins[start : start + chunk]
            mu = np.mean(w_c, axis=-1, keepdims=True)
            sd = np.std(w_c, axis=-1, keepdims=True)
            valid_rows = (sd[:, 0] >= 1e-12)
            if not np.any(valid_rows):
                continue
            safe_sd = np.where(sd >= 1e-12, sd, 1.0)
            u = ndtr((w_c - mu) / safe_sd)
            z = np.clip(np.floor(classes * u + 0.5).astype(np.int64), 1, classes)
            diffs = np.diff(z, axis=-1) + (classes - 1)  # (B, W-1)
            n_pat = window - emb_dim + 1
            codes = np.zeros((len(w_c), n_pat), dtype=np.int64)
            for k in range(emb_dim - 1):
                codes = codes * base + diffs[:, k : k + n_pat]
            # Vectorized histogram across pattern space 0..max_patterns-1
            hist = np.zeros((len(w_c), max_patterns), dtype=np.float64)
            row_idx = np.broadcast_to(np.arange(len(w_c))[:, None], codes.shape)
            np.add.at(hist, (row_idx, codes), 1.0)
            probs = hist / float(n_pat)
            ent = -np.sum(
                np.where(probs > 0.0, probs * np.log(np.maximum(probs, 1e-12)), 0.0), axis=-1
            )
            vals = np.where(valid_rows, np.clip(ent / denom, 0.0, 1.0), 0.0)
            out[window - 1 + start : window - 1 + start + len(w_c)] = vals
    return out


def _vec_causal_levy_rsig(increments: np.ndarray, *, window: int = 15) -> np.ndarray:
    dx = np.asarray(increments, dtype=np.float64)
    T, C = dx.shape
    pairs = [(i, j) for i in range(C) for j in range(i + 1, C)]
    out = np.zeros((T, len(pairs)), dtype=np.float64)
    if T < 2:
        return out

    prefix = min(window - 1, T)
    for t in range(1, prefix):
        seg = dx[: t + 1]
        path_prev = np.vstack([np.zeros((1, C), dtype=np.float64), np.cumsum(seg[:-1], axis=0)])
        levy = 0.5 * (path_prev.T @ seg - (path_prev.T @ seg).T)
        for p_idx, (i, j) in enumerate(pairs):
            out[t, p_idx] = levy[i, j]

    if T >= window:
        # sliding_window_view along axis 0 -> (M, C, W) -> transpose to (M, W, C)
        wins = np.transpose(sliding_window_view(dx, window, axis=0), (0, 2, 1))
        chunk = 32768
        for start in range(0, len(wins), chunk):
            seg = wins[start : start + chunk]  # (B, W, C)
            zeros = np.zeros((len(seg), 1, C), dtype=np.float64)
            path_prev = np.concatenate([zeros, np.cumsum(seg[:, :-1, :], axis=1)], axis=1)
            iter_int = np.einsum("bwi,bwj->bij", path_prev, seg)
            levy = 0.5 * (iter_int - np.swapaxes(iter_int, 1, 2))
            for p_idx, (i, j) in enumerate(pairs):
                out[window - 1 + start : window - 1 + start + len(seg), p_idx] = levy[:, i, j]
    return out


def _vec_causal_bures_manifold(
    sector_returns: np.ndarray,
    *,
    window: int = 30,
    ridge: float = 1e-4,
    top_k: int = 2,
) -> dict[str, np.ndarray]:
    x = np.asarray(sector_returns, dtype=np.float64)
    T, S = x.shape
    vel = np.zeros(T, dtype=np.float64)
    ar = np.zeros(T, dtype=np.float64)
    top1 = np.zeros(T, dtype=np.float64)
    if T == 0:
        return {"bures_velocity": vel, "absorption_ratio": ar, "top_eig_share": top1}

    eye = np.eye(S, dtype=np.float64)
    # Build all T causal correlation matrices (T, S, S) in chunks, then batched eigh!
    corrs = np.broadcast_to(eye, (T, S, S)).copy()
    for t in range(3, min(window - 1, T)):
        seg = x[: t + 1]
        c = seg - np.mean(seg, axis=0, keepdims=True)
        sd = np.std(c, axis=0, keepdims=True)
        z = np.where(sd > 1e-10, c / np.where(sd > 1e-10, sd, 1.0), 0.0)
        cm = (z.T @ z) / float(len(seg))
        const = sd.ravel() <= 1e-10
        if np.any(const):
            cm[const, :] = 0.0
            cm[:, const] = 0.0
            np.fill_diagonal(cm, 1.0)
        corrs[t] = (1.0 - ridge) * (0.5 * (cm + cm.T)) + ridge * eye

    if T >= window:
        wins = np.transpose(sliding_window_view(x, window, axis=0), (0, 2, 1))  # (M, W, S)
        chunk = 16384
        for start in range(0, len(wins), chunk):
            seg = wins[start : start + chunk]
            c = seg - np.mean(seg, axis=1, keepdims=True)
            sd = np.std(c, axis=1, keepdims=True)
            const = sd[:, 0, :] <= 1e-10  # (B, S)
            z = np.where(sd > 1e-10, c / np.where(sd > 1e-10, sd, 1.0), 0.0)
            cm = np.einsum("bwi,bwj->bij", z, z) / float(window)
            if np.any(const):
                mask_3d = const[:, :, None] | const[:, None, :]
                cm = np.where(mask_3d, 0.0, cm)
                diag_idx = np.arange(S)
                cm[:, diag_idx, diag_idx] = 1.0
            cm = (1.0 - ridge) * (0.5 * (cm + np.swapaxes(cm, 1, 2))) + ridge * eye[None, :, :]
            corrs[window - 1 + start : window - 1 + start + len(seg)] = cm

    # Batched eigendecomposition for Absorption Ratio & matrix square roots A^{1/2}
    chunk_e = 16384
    sqrt_mats = np.zeros_like(corrs)
    traces_reg = np.zeros(T, dtype=np.float64)
    k = min(top_k, S)
    for start in range(0, T, chunk_e):
        sub = corrs[start : start + chunk_e]
        vals, vecs = np.linalg.eigh(sub)  # ascending eigenvalues (B, S)
        vals_pos = np.maximum(vals, 0.0)
        tot = np.maximum(np.sum(vals_pos, axis=-1), 1e-12)
        ar[start : start + len(sub)] = np.sum(vals_pos[:, S - k :], axis=-1) / tot
        top1[start : start + len(sub)] = vals_pos[:, -1] / tot

        sub_reg = sub + ridge * eye[None, :, :]
        vals_r = np.maximum(vals + ridge, ridge)
        # vecs @ diag(sqrt(vals_r)) @ vecs^T
        sqrt_sub = np.einsum("bij,bj,bkj->bik", vecs, np.sqrt(vals_r), vecs)
        sqrt_mats[start : start + len(sub)] = sqrt_sub
        traces_reg[start : start + len(sub)] = np.trace(sub_reg, axis1=1, axis2=2)

    # Bures-Wasserstein velocity d_BW(C_{t-1}, C_t)
    for start in range(1, T, chunk_e):
        end = min(T, start + chunk_e)
        a_sq = sqrt_mats[start - 1 : end - 1]
        b_reg = corrs[start:end] + ridge * eye[None, :, :]
        mid = np.einsum("bij,bjk,bkl->bil", a_sq, b_reg, a_sq)
        mid = 0.5 * (mid + np.swapaxes(mid, 1, 2))
        eig_mid = np.maximum(np.linalg.eigvalsh(mid), 0.0)
        dist_sq = traces_reg[start - 1 : end - 1] + traces_reg[start:end] - 2.0 * np.sum(
            np.sqrt(eig_mid), axis=-1
        )
        vel[start:end] = np.sqrt(np.maximum(dist_sq, 0.0))

    return {"bures_velocity": vel, "absorption_ratio": ar, "top_eig_share": top1}


def _vec_fcix_dispersion(returns_2d: np.ndarray, window: int = 15) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(returns_2d, dtype=np.float64)
    T, N = r.shape
    fcix_corr = np.zeros(T, dtype=np.float64)
    fcix_disp = np.zeros(T, dtype=np.float64)
    if T < 2 or N == 0:
        return fcix_corr, fcix_disp

    idx_ret = np.mean(r, axis=1)
    prefix = min(window - 1, T)
    for t in range(1, prefix):
        iv = float(np.var(idx_ret[: t + 1], ddof=0))
        sv = float(np.mean(np.var(r[: t + 1], axis=0, ddof=0)))
        if sv > 1e-12:
            fcix_corr[t] = float(np.clip(iv / sv, 0.0, 1.0))
        fcix_disp[t] = math.sqrt(max(sv - iv, 0.0))

    if T >= window:
        w_idx = sliding_window_view(idx_ret, window)
        iv_all = np.var(w_idx, axis=-1, ddof=0)
        wins = sliding_window_view(r, window, axis=0)  # (M, N, W)
        chunk = 16384
        for start in range(0, len(wins), chunk):
            sv_c = np.mean(np.var(wins[start : start + chunk], axis=-1, ddof=0), axis=-1)
            iv_c = iv_all[start : start + len(sv_c)]
            fcix_corr[window - 1 + start : window - 1 + start + len(sv_c)] = np.where(
                sv_c > 1e-12, np.clip(iv_c / np.maximum(sv_c, 1e-12), 0.0, 1.0), 0.0
            )
            fcix_disp[window - 1 + start : window - 1 + start + len(sv_c)] = np.sqrt(
                np.maximum(sv_c - iv_c, 0.0)
            )
    return fcix_corr, fcix_disp


def _build_tier_c_vcrb_walls_and_events(
    spy_open: np.ndarray,
    spy_high: np.ndarray,
    spy_low: np.ndarray,
    spy_close: np.ndarray,
    spy_vol: np.ndarray,
    spy_trades: np.ndarray,
    edge_spread_bps: np.ndarray,
    session_ids: np.ndarray,
    mins_to_flat: np.ndarray,
    *,
    tick_size: float = 0.01,
    halflife_min: float = 30.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build strictly causal intra-session decaying VCRB/PoC walls, LOB frames & MBO events.

    Operates in SPY cent-tick space (``tick_size = $0.01``) session by session so every bar ``t``
    depends exclusively on bars ``<= t`` within the same XNYS trading day.
    """
    n = len(spy_close)
    bid_walls = np.zeros((n, 5, 8), dtype=np.float32)
    ask_walls = np.zeros((n, 5, 8), dtype=np.float32)
    lob_frames = np.zeros((n, 40), dtype=np.float32)
    ev_types = np.full((n, 4), L1_EVENT_CODES["Neutral_Trade"], dtype=np.uint8)
    ev_cont = np.zeros((n, 4, 5), dtype=np.float32)
    slow_stats = np.zeros((n, 12), dtype=np.float32)
    bid_px_out = np.zeros(n, dtype=np.float64)
    ask_px_out = np.zeros(n, dtype=np.float64)

    if n == 0:
        return (
            bid_walls,
            ask_walls,
            lob_frames,
            ev_types,
            ev_cont,
            slow_stats,
            bid_px_out,
            ask_px_out,
        )

    decay_1m = 0.5 ** (1.0 / max(halflife_min, 1.0))
    log_c = np.log(np.maximum(spy_close, _EPS))

    # Locate contiguous session boundaries
    sess_breaks = np.flatnonzero(np.diff(session_ids) != 0) + 1
    bounds = np.concatenate([[0], sess_breaks, [n]])

    for b_idx in range(len(bounds) - 1):
        s_lo = int(bounds[b_idx])
        s_hi = int(bounds[b_idx + 1])
        if s_hi <= s_lo:
            continue

        # Fixed cent grid anchored strictly on session open spy_open[s_lo] (zero lookahead)
        center_tick = max(100, int(round(float(spy_open[s_lo]) / tick_size)))
        half_span = max(2500, int(round(0.15 * center_tick)))
        min_tick = max(1, center_tick - half_span)
        max_tick = center_tick + half_span
        grid_len = max_tick - min_tick + 1

        vcrb = np.zeros(grid_len, dtype=np.float64)
        prev_bp_tick: int | None = None
        prev_ap_tick: int | None = None

        for t in range(s_lo, s_hi):
            vcrb *= decay_1m
            o_px = float(spy_open[t])
            h_px = max(float(spy_high[t]), o_px)
            l_px = min(float(spy_low[t]), o_px)
            c_px = float(spy_close[t])
            vol = max(float(spy_vol[t]), 1.0)
            ntr = max(float(spy_trades[t]), 1.0)

            # Causal effective spread in ticks (at least 1 cent on SPY)
            est_spr_px = max(tick_size, float(edge_spread_bps[t]) * c_px)
            spr_ticks = float(np.clip(round(est_spr_px / tick_size), 1, 8))
            half_spr = 0.5 * spr_ticks * tick_size
            bp = max(tick_size, c_px - half_spr)
            ap = c_px + half_spr
            bid_px_out[t] = bp
            ask_px_out[t] = ap
            mid = 0.5 * (bp + ap)

            lo_bin = int(np.clip(int(round(l_px / tick_size)) - min_tick, 0, grid_len - 1))
            hi_bin = int(np.clip(int(round(h_px / tick_size)) - min_tick, lo_bin, grid_len - 1))
            c_bin = int(np.clip(int(round(c_px / tick_size)) - min_tick, 0, grid_len - 1))
            bp_bin = int(np.clip(int(round(bp / tick_size)) - min_tick, 0, grid_len - 1))
            ap_bin = int(np.clip(int(round(ap / tick_size)) - min_tick, bp_bin, grid_len - 1))

            # Distribute bar's volume causally across [lo_bin..hi_bin] + close concentration
            span_bins = hi_bin - lo_bin + 1
            vcrb[lo_bin : hi_bin + 1] += (0.65 * vol) / float(span_bins)
            vcrb[c_bin] += 0.35 * vol

            # Lee-Ready close-location buyer vs seller volume split strictly within bar t
            clv = (c_px - l_px) / max(h_px - l_px, tick_size)
            clv = float(np.clip(clv, 0.05, 0.95))
            buy_vol = vol * clv
            sell_vol = vol * (1.0 - clv)
            ofi_raw = buy_vol - sell_vol
            ofi_signed = math.copysign(math.log1p(abs(ofi_raw)), ofi_raw)

            # 4 causal atomic events for #1 MBOFusion
            bid_ev = (
                L1_EVENT_CODES["Bid_Add"]
                if (prev_bp_tick is None or bp_bin >= prev_bp_tick)
                else L1_EVENT_CODES["Bid_Pull"]
            )
            ask_ev = (
                L1_EVENT_CODES["Ask_Add"]
                if (prev_ap_tick is None or ap_bin <= prev_ap_tick)
                else L1_EVENT_CODES["Ask_Pull"]
            )
            prev_bp_tick = bp_bin
            prev_ap_tick = ap_bin

            ev_types[t, 0] = bid_ev
            ev_types[t, 1] = ask_ev
            ev_types[t, 2] = L1_EVENT_CODES["Buy_Trade"]
            ev_types[t, 3] = L1_EVENT_CODES["Sell_Trade"]

            dt_log = math.log1p(1.5e7 / max(ntr, 1.0))
            ev_cont[t, 0] = [1.0, 0.0, math.log1p(0.25 * buy_vol), dt_log, -0.5 * spr_ticks]
            ev_cont[t, 1] = [-1.0, 0.0, math.log1p(0.25 * sell_vol), dt_log, 0.5 * spr_ticks]
            ev_cont[t, 2] = [
                1.0,
                math.log1p(0.5 * spr_ticks),
                math.log1p(buy_vol),
                dt_log,
                float(np.clip((h_px - mid) / tick_size, -50.0, 50.0)),
            ]
            ev_cont[t, 3] = [
                -1.0,
                math.log1p(0.5 * spr_ticks),
                math.log1p(sell_vol),
                dt_log,
                float(np.clip((l_px - mid) / tick_size, -50.0, 50.0)),
            ]

            # 10-level LOB frame (40,) for #2 TLOB
            frame = lob_frames[t]
            for lvl in range(10):
                a_b = min(grid_len - 1, ap_bin + lvl)
                b_b = max(0, bp_bin - lvl)
                a_px_l = (min_tick + a_b) * tick_size
                b_px_l = (min_tick + b_b) * tick_size
                base_c = 4 * lvl
                frame[base_c] = float((a_px_l - mid) / tick_size)
                frame[base_c + 1] = float(math.log1p(max(vcrb[a_b], 0.0)))
                frame[base_c + 2] = float((b_px_l - mid) / tick_size)
                frame[base_c + 3] = float(math.log1p(max(vcrb[b_b], 0.0)))

            # Top-5 Bid & Top-5 Ask decaying VCRB/PoC liquidity walls (5, 8)
            tot_vcrb = float(np.sum(vcrb)) + _EPS
            poc_idx = int(np.argmax(vcrb))
            mid_bin = int(np.clip(int(round(mid / tick_size)) - min_tick, 0, grid_len - 1))

            bid_slice = vcrb[: mid_bin + 1]
            nz_b = np.flatnonzero(bid_slice > 0.0)
            if len(nz_b) > 0:
                # Deterministic tie-break: largest volume first, then closest to mid_bin (-bin)
                vals_b = bid_slice[nz_b]
                order_b = np.lexsort((-nz_b, -vals_b))[: min(5, len(nz_b))]
                cand_b = nz_b[order_b]
                add_r = buy_vol / 60.0
                pull_r = sell_vol / 60.0
                for rank, b_i in enumerate(cand_b):
                    v_b = float(bid_slice[b_i])
                    if v_b <= 0.0:
                        continue
                    px_b = (min_tick + int(b_i)) * tick_size
                    dist_t = abs(mid - px_b) / tick_size
                    q_surv = float(np.clip(v_b / (v_b + sell_vol + 1.0), 0.0, 1.0))
                    bid_walls[t, rank] = [
                        dist_t,
                        math.log1p(v_b),
                        v_b / tot_vcrb,
                        (add_r - pull_r) / (add_r + pull_r + 1.0),
                        math.log1p(pull_r),
                        math.log1p(add_r),
                        q_surv,
                        1.0 if int(b_i) == poc_idx else 0.0,
                    ]

            ask_slice = vcrb[mid_bin:]
            nz_a = np.flatnonzero(ask_slice > 0.0)
            if len(nz_a) > 0:
                # Deterministic tie-break: largest volume first, then closest to mid_bin (+rel_bin)
                vals_a = ask_slice[nz_a]
                order_a = np.lexsort((nz_a, -vals_a))[: min(5, len(nz_a))]
                cand_a = nz_a[order_a]
                add_r_a = sell_vol / 60.0
                pull_r_a = buy_vol / 60.0
                for rank, rel_a in enumerate(cand_a):
                    v_a = float(ask_slice[rel_a])
                    if v_a <= 0.0:
                        continue
                    abs_a = mid_bin + int(rel_a)
                    px_a = (min_tick + abs_a) * tick_size
                    dist_t = abs(px_a - mid) / tick_size
                    q_surv = float(np.clip(v_a / (v_a + buy_vol + 1.0), 0.0, 1.0))
                    ask_walls[t, rank] = [
                        dist_t,
                        math.log1p(v_a),
                        v_a / tot_vcrb,
                        -(add_r_a - pull_r_a) / (add_r_a + pull_r_a + 1.0),
                        math.log1p(pull_r_a),
                        math.log1p(add_r_a),
                        q_surv,
                        1.0 if abs_a == poc_idx else 0.0,
                    ]

            # 12-dim slow_stats strictly from <= t
            d1 = float(log_c[t] - log_c[t - 1]) if t > s_lo else 0.0
            d5 = float(log_c[t] - log_c[max(s_lo, t - 5)])
            d15 = float(log_c[t] - log_c[max(s_lo, t - 15)])
            if t > s_lo:
                seg_r = np.diff(log_c[max(s_lo, t - 15) : t + 1])
                rv15 = float(np.sqrt(np.mean(seg_r * seg_r))) if len(seg_r) > 0 else 0.0
            else:
                rv15 = 0.0
            l1_depth = float(vcrb[bp_bin] + vcrb[ap_bin])
            trade_rate = ntr / 60.0
            add_rate = 1.5 * trade_rate * clv
            cancel_rate = 1.5 * trade_rate * (1.0 - clv)
            otr = (add_rate + cancel_rate) / max(trade_rate, 1e-3)
            t_flat_norm = float(np.clip(mins_to_flat[t] / 385.0, 0.0, 1.0))
            slow_stats[t] = [
                d1,
                d5,
                d15,
                rv15,
                spr_ticks,
                math.log1p(max(l1_depth, 0.0)),
                math.log1p(add_rate),
                math.log1p(cancel_rate),
                math.log1p(trade_rate),
                math.log1p(otr),
                ofi_signed,
                t_flat_norm,
            ]

    return (
        bid_walls,
        ask_walls,
        lob_frames,
        ev_types,
        ev_cont,
        slow_stats,
        bid_px_out,
        ask_px_out,
    )


def _compute_vectorized_targets(
    prices: np.ndarray,
    spreads_px: np.ndarray,
    t0_epoch_s: np.ndarray,
    flat_by_epoch_s: np.ndarray,
    *,
    horizon_min: int = 15,
    pt_vol_mult: float = 1.5,
    sl_vol_mult: float = 1.0,
    min_barrier_ticks: int = 3,
    tick_size: float = 0.01,
    vol_ewma_span_min: int = 30,
) -> dict[str, np.ndarray]:
    """Vectorized 15:55 ET / 12:55 ET-capped Triple-Barrier, 15m trajectory & TLOB labels."""
    px = np.maximum(np.asarray(prices, dtype=np.float64), _EPS)
    n = len(px)
    vol_1m = ewma_volatility_1m(px, span_min=vol_ewma_span_min)
    h_scale = math.sqrt(float(horizon_min))
    floor_ret = (float(min_barrier_ticks) * float(tick_size)) / px
    pt_ret = np.maximum(pt_vol_mult * vol_1m * h_scale, floor_ret)
    sl_ret = np.maximum(sl_vol_mult * vol_1m * h_scale, floor_ret)

    t0_idx = np.arange(n, dtype=np.int64)
    t1_idx = t0_idx.copy()
    labels_signed = np.zeros(n, dtype=np.int64)
    realized_ret = np.zeros(n, dtype=np.float32)
    sweep_labels = np.zeros(n, dtype=np.float32)
    fwd_1m_rets = np.zeros((n, horizon_min), dtype=np.float32)
    fwd_cum_ticks = np.zeros((n, horizon_min), dtype=np.float32)

    t_vert = np.minimum(t0_epoch_s + float(horizon_min * 60), flat_by_epoch_s)
    already_flat = t0_epoch_s >= flat_by_epoch_s

    resolved = already_flat.copy()
    log_px = np.log(px)

    for step in range(1, horizon_min + 1):
        j_idx = np.minimum(t0_idx + step, n - 1)
        tj = t0_epoch_s[j_idx]
        in_window = (~already_flat) & (j_idx > t0_idx) & (tj <= t_vert)

        # Step-by-step 1m log return & cumulative tick path (zeroed outside session flat deadline)
        prev_idx = np.minimum(t0_idx + step - 1, n - 1)
        step_log_r = np.where(in_window, log_px[j_idx] - log_px[prev_idx], 0.0)
        fwd_1m_rets[:, step - 1] = step_log_r.astype(np.float32)

        prev_ticks = fwd_cum_ticks[:, step - 2] if step > 1 else np.zeros(n, dtype=np.float32)
        cum_t = np.where(
            in_window,
            np.clip((px[j_idx] - px) / tick_size, -50.0, 50.0),
            prev_ticks,
        )
        fwd_cum_ticks[:, step - 1] = cum_t.astype(np.float32)

        # Update vertical last_valid_j while unresolved
        active_unresolved = in_window & (~resolved)
        t1_idx = np.where(active_unresolved, j_idx, t1_idx)

        rj = (px[j_idx] - px) / px
        hit_pt = active_unresolved & (rj >= pt_ret)
        hit_sl = active_unresolved & (~hit_pt) & (rj <= -sl_ret)

        labels_signed = np.where(hit_pt, 1, labels_signed)
        labels_signed = np.where(hit_sl, -1, labels_signed)
        if step <= 5:
            sweep_labels = np.where(hit_pt | hit_sl, 1.0, sweep_labels)

        resolved = resolved | hit_pt | hit_sl

    realized_ret = ((px[t1_idx] - px) / px).astype(np.float32)
    uniqueness = compute_concurrency_uniqueness(t0_idx, t1_idx, n).astype(np.float32)
    tlob_cls = compute_spread_clearing_labels(
        px, spreads_px, smooth_window=5, horizon_bars=10
    ).astype(np.int64)

    return {
        "t1_epoch_s": t0_epoch_s[t1_idx],
        "tbl_labels": (labels_signed + 1).astype(np.int64),  # {-1,0,+1} -> {0,1,2}
        "tbl_realized_ret": realized_ret,
        "uniqueness_weights": uniqueness,
        "sweep_labels": sweep_labels,
        "tlob_labels": tlob_cls,
        "fwd_1m_rets_15": fwd_1m_rets,
        "fwd_cum_ticks_15": fwd_cum_ticks,
    }


def _align_bars_pit_to_grid(
    grid_ts_utc: pd.Series,
    bars_df: pd.DataFrame | None,
    *,
    fallback_px: float = 100.0,
) -> dict[str, np.ndarray]:
    """Strictly causal ``released_at <= grid_ts`` reindexing onto the 1m RTH decision grid."""
    n = len(grid_ts_utc)
    if bars_df is None or bars_df.empty:
        full_px = np.full(n, fallback_px, dtype=np.float64)
        return {
            "open": full_px.copy(),
            "high": full_px.copy(),
            "low": full_px.copy(),
            "close": full_px.copy(),
            "volume": np.zeros(n, dtype=np.float64),
            "trade_count": np.zeros(n, dtype=np.float64),
            "exact_bar": np.zeros(n, dtype=bool),
        }

    rel_col = "released_at" if "released_at" in bars_df.columns else "ts"
    sub = bars_df.copy()
    sub["_rel"] = pd.to_datetime(sub[rel_col], utc=True)
    sub = sub.sort_values("_rel", kind="mergesort").drop_duplicates(subset=["_rel"], keep="last")
    if "trade_count" not in sub.columns:
        sub["trade_count"] = 0

    left = pd.DataFrame({"_grid_ts": pd.to_datetime(grid_ts_utc, utc=True)})
    merged = pd.merge_asof(
        left,
        sub[["_rel", "open", "high", "low", "close", "volume", "trade_count"]],
        left_on="_grid_ts",
        right_on="_rel",
        direction="backward",
    )

    exact = (merged["_rel"] == merged["_grid_ts"]).to_numpy(dtype=bool)
    c_raw = merged["close"].to_numpy(dtype=np.float64)
    # Forward-only causal seed if very first few minutes lacked a bar (never backfill from future!)
    first_valid = np.flatnonzero(np.isfinite(c_raw))
    if len(first_valid) == 0:
        c_raw[:] = fallback_px
    elif first_valid[0] > 0:
        c_raw[: first_valid[0]] = fallback_px
    # Strict causal forward fill across any missing gaps
    c_ff = pd.Series(c_raw).ffill().fillna(fallback_px).to_numpy(dtype=np.float64)

    o = np.where(exact, merged["open"].to_numpy(dtype=np.float64), c_ff)
    h = np.where(exact, merged["high"].to_numpy(dtype=np.float64), c_ff)
    low = np.where(exact, merged["low"].to_numpy(dtype=np.float64), c_ff)
    vol = np.where(exact, merged["volume"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    ntr = np.where(exact, merged["trade_count"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    return {
        "open": np.where(np.isfinite(o), o, c_ff),
        "high": np.where(np.isfinite(h), h, c_ff),
        "low": np.where(np.isfinite(low), low, c_ff),
        "close": c_ff,
        "volume": np.maximum(vol, 0.0),
        "trade_count": np.maximum(ntr, 0.0),
        "exact_bar": exact,
    }


def _source_relevance_prior(source: str, has_tickers: bool) -> float:
    src = (source or "").strip().lower()
    if src in ("sec_edgar_8k", "edgar_8k", "8-k"):
        return 0.90 if src != "edgar_8k" else 0.85
    if src in ("fed_fomc", "fomc"):
        return 0.95
    if src == "alpaca_news":
        return 0.80 if has_tickers else 0.60
    if src == "gdelt":
        return 0.70 if has_tickers else 0.45
    return 0.75 if has_tickers else 0.50


def _title_lexical_embedding(
    title: str,
    source: str,
    tickers: Sequence[str],
    dim: int,
) -> np.ndarray:
    words = [w.lower() for w in _WORD_RE.findall(title or "")][:16]
    pos = sum(1 for w in words if w in _POS_TITLE_WORDS)
    neg = sum(1 for w in words if w in _NEG_TITLE_WORDS)
    sent = float(np.clip((pos - neg) / max(pos + neg, 2), -1.0, 1.0))
    p_rel = _source_relevance_prior(source, bool(tickers))
    return encode_news_digest_embedding(
        keywords=words,
        sentiment=sent,
        event_type=source or "headline",
        p_relevant=p_rel,
        tickers=tickers,
        dim=dim,
    )


def _fast_lexical_article_embeddings_batch(
    texts: Sequence[str],
    sources: Sequence[str],
    tickers_list: Sequence[Sequence[str]],
    dim: int,
    token_cache: dict[str, tuple[int, float, int, float]],
) -> np.ndarray:
    """Fast memoized BLAKE2b 64-dim embeddings matching ``encode_news_digest_embedding``."""
    n = len(texts)
    proj_dim = dim - 4
    out = np.zeros((n, dim), dtype=np.float32)
    if n == 0:
        return out

    def _lookup_tok(token: str) -> tuple[int, float, int, float]:
        hit = token_cache.get(token)
        if hit is not None:
            return hit
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
        idx1 = int.from_bytes(digest[0:4], "little") % proj_dim
        sign1 = 1.0 if (digest[4] & 1) == 0 else -1.0
        idx2 = int.from_bytes(digest[5:9], "little") % proj_dim
        sign2 = 0.5 if (digest[9] & 1) == 0 else -0.5
        val = (idx1, sign1, idx2, sign2)
        token_cache[token] = val
        return val

    hash_mat = np.zeros((n, proj_dim), dtype=np.float64)
    for i in range(n):
        words = [w.lower() for w in _WORD_RE.findall(texts[i] or "")][:24]
        tks = [str(t).upper().strip() for t in (tickers_list[i] or ()) if str(t).strip()]
        src = (sources[i] or "headline").strip().lower() or "headline"

        pos = sum(1 for w in words if w in _POS_TITLE_WORDS)
        neg = sum(1 for w in words if w in _NEG_TITLE_WORDS)
        sent = float(np.clip((pos - neg) / max(pos + neg, 2), -1.0, 1.0))
        p_rel = _source_relevance_prior(src, bool(tks))

        out[i, 0] = sent
        out[i, 1] = p_rel
        out[i, 2] = math.log1p(len(tks))
        out[i, 3] = math.log1p(len(words))

        row_h = hash_mat[i]
        i1, s1, i2, s2 = _lookup_tok(f"evt:{src}")
        row_h[i1] += 1.5 * s1
        row_h[i2] += 1.5 * s2
        for w in words:
            i1, s1, i2, s2 = _lookup_tok(f"kw:{w}")
            row_h[i1] += s1
            row_h[i2] += s2
        for tk in tks:
            i1, s1, i2, s2 = _lookup_tok(f"tk:{tk}")
            row_h[i1] += 0.75 * s1
            row_h[i2] += 0.75 * s2

    norms = np.linalg.norm(hash_mat, axis=1, keepdims=True)
    valid_n = norms[:, 0] > 0.0
    if np.any(valid_n):
        hash_mat[valid_n] /= norms[valid_n]
    out[:, 4:] = hash_mat.astype(np.float32)
    return out


def _stream_v2_pit_articles(
    parquet_path: Path,
    *,
    min_known_ep: float,
    max_known_ep: float,
    news_dim: int,
    seen_dedup_keys: set[tuple[int, str]],
) -> list[tuple[float, np.ndarray]]:
    """Stream ``v2/data/clean/articles.parquet`` strictly enforcing ``known_time <= T``."""
    if not parquet_path.exists():
        return []

    pf = pq.ParquetFile(parquet_path)
    schema_names = set(pf.schema_arrow.names)
    need_cols = ["published_time", "known_time", "symbols", "headline", "body", "source"]
    read_cols = [c for c in need_cols if c in schema_names]
    token_cache: dict[str, tuple[int, float, int, float]] = {}
    events_out: list[tuple[float, np.ndarray]] = []

    for batch in pf.iter_batches(batch_size=65536, columns=read_cols):
        if batch.num_rows == 0:
            continue
        pub_ns = (
            batch.column("published_time")
            .cast(pa.timestamp("ns", tz="UTC"))
            .cast(pa.int64())
            .to_numpy(zero_copy_only=False)
        )
        known_ns = (
            batch.column("known_time")
            .cast(pa.timestamp("ns", tz="UTC"))
            .cast(pa.int64())
            .to_numpy(zero_copy_only=False)
        )
        pub_ep = pub_ns.astype(np.float64) * 1e-9
        known_ep = known_ns.astype(np.float64) * 1e-9
        ready_ep = np.maximum(pub_ep, known_ep)

        keep_mask = (
            np.isfinite(known_ep)
            & np.isfinite(ready_ep)
            & (known_ep >= min_known_ep)
            & (known_ep <= max_known_ep)
            & (ready_ep <= max_known_ep)
        )
        if not np.any(keep_mask):
            continue

        keep_idx = np.flatnonzero(keep_mask)
        sub_b = batch.take(pa.array(keep_idx, type=pa.int64()))
        sub_ready = ready_ep[keep_idx]

        headlines = sub_b.column("headline").to_pylist()
        bodies = (
            sub_b.column("body").to_pylist()
            if "body" in schema_names
            else [""] * len(headlines)
        )
        sources = (
            sub_b.column("source").to_pylist()
            if "source" in schema_names
            else ["news"] * len(headlines)
        )
        symbols_col = (
            sub_b.column("symbols").to_pylist()
            if "symbols" in schema_names
            else [[] for _ in range(len(headlines))]
        )

        kept_ready: list[float] = []
        kept_texts: list[str] = []
        kept_sources: list[str] = []
        kept_syms: list[Sequence[str]] = []

        for r_ep, hl_raw, bd_raw, src_raw, sym_raw in zip(
            sub_ready, headlines, bodies, sources, symbols_col, strict=True
        ):
            hl = str(hl_raw or "")
            dedup_key = (int(round(float(r_ep))), hl[:64].strip().lower())
            if dedup_key in seen_dedup_keys:
                continue
            seen_dedup_keys.add(dedup_key)
            bd_snip = str(bd_raw or "")[:200]
            txt = f"{hl} {bd_snip}" if bd_snip else hl
            kept_ready.append(float(r_ep))
            kept_texts.append(txt)
            kept_sources.append(str(src_raw or "news"))
            kept_syms.append(list(sym_raw or ()))

        if kept_ready:
            embs = _fast_lexical_article_embeddings_batch(
                kept_texts, kept_sources, kept_syms, news_dim, token_cache
            )
            for i_row, r_val in enumerate(kept_ready):
                events_out.append((r_val, embs[i_row]))

    return events_out


def _load_pit_membership_intervals(
    v2_membership_path: Path | None,
    spx_membership_rows: Sequence[tuple[Any, ...]],
) -> list[tuple[str, float, float]]:
    """Combine ``v2`` PIT ``membership_intervals.parquet`` and ``public.index_membership``."""
    raw_by_tk: dict[str, list[tuple[float, float]]] = {}

    if v2_membership_path is not None and v2_membership_path.exists():
        tbl = pq.read_table(
            v2_membership_path,
            columns=["symbol", "start_date_utc", "end_date_utc", "known_time"],
        )
        df_m = tbl.to_pandas()
        st_ser = pd.to_datetime(df_m["start_date_utc"], utc=True)
        kn_ser = pd.to_datetime(df_m["known_time"], utc=True)
        en_ser = pd.to_datetime(df_m["end_date_utc"], utc=True)
        for sym, st_dt, kn_dt, en_dt in zip(
            df_m["symbol"].tolist(),
            st_ser.tolist(),
            kn_ser.tolist(),
            en_ser.tolist(),
            strict=True,
        ):
            tk = str(sym or "").strip().upper()
            if not tk or pd.isna(st_dt) or pd.isna(kn_dt):
                continue
            eff_start = max(float(st_dt.timestamp()), float(kn_dt.timestamp()))
            eff_end = float(en_dt.timestamp()) if pd.notna(en_dt) else float("inf")
            if eff_end > eff_start:
                raw_by_tk.setdefault(tk, []).append((eff_start, eff_end))

    if spx_membership_rows:
        snap_by_rel: dict[float, set[str]] = {}
        for _snap_at, rel_at, tk_raw in spx_membership_rows:
            tk = str(tk_raw or "").strip().upper()
            if tk and rel_at is not None:
                r_ep = rel_at.astimezone(UTC).timestamp()
                snap_by_rel.setdefault(r_ep, set()).add(tk)
        sorted_rels = sorted(snap_by_rel.keys())

        if not raw_by_tk:
            # Convert snapshot series into exact half-open PIT intervals [r_start, r_exit)
            open_start: dict[str, float] = {}
            for r_ep in sorted_rels:
                cur_set = snap_by_rel[r_ep]
                for tk_open in list(open_start.keys()):
                    if tk_open not in cur_set:
                        s_ep = open_start.pop(tk_open)
                        if r_ep > s_ep:
                            raw_by_tk.setdefault(tk_open, []).append((s_ep, r_ep))
                for tk_in in cur_set:
                    if tk_in not in open_start:
                        open_start[tk_in] = r_ep
            for tk_open, s_ep in open_start.items():
                raw_by_tk.setdefault(tk_open, []).append((s_ep, float("inf")))
        else:
            # Union any newer public.index_membership additions not yet in v2 intervals
            for r_ep in sorted_rels:
                for tk_in in snap_by_rel[r_ep]:
                    existing = raw_by_tk.get(tk_in, [])
                    covered = any(s <= r_ep < e for s, e in existing)
                    if not covered:
                        raw_by_tk.setdefault(tk_in, []).append((r_ep, float("inf")))

    # Coalesce overlapping or touching intervals per ticker
    merged_out: list[tuple[str, float, float]] = []
    for tk in sorted(raw_by_tk.keys()):
        ivs = sorted(raw_by_tk[tk], key=lambda p: (p[0], p[1]))
        cur_s, cur_e = ivs[0]
        for nxt_s, nxt_e in ivs[1:]:
            if nxt_s <= cur_e:
                cur_e = max(cur_e, nxt_e)
            else:
                merged_out.append((tk, cur_s, cur_e))
                cur_s, cur_e = nxt_s, nxt_e
        merged_out.append((tk, cur_s, cur_e))
    return merged_out


def allocate_dynamic_pit_slots(
    t0_sp500: np.ndarray,
    intervals: Sequence[tuple[str, float, float]],
    *,
    max_stocks: int = 500,
    swap_cooldown_bars: int = 24,
) -> DynamicSlotSchedule:
    """Assign ``0..max_stocks-1`` slots strictly causally with dynamic reuse & swap cooldown.

    - At ``t0_sp500[0]``, active PIT members (``eff_start <= t0_sp500[0] < eff_end``) are sorted
      alphabetically and assigned slots ``0..K-1`` (up to ``max_stocks``) with zero cooldown.
    - Whenever an occupant exits at ``T >= eff_end``, its slot becomes free and is deterministically
      assigned to the earliest waiting/incoming PIT addition (ordered by ``(eff_start, ticker)``).
    - Every recycled slot enforces a ``swap_cooldown_bars`` (default ``24``) inactive mask window
      ``[bar_lo, bar_lo + 24)`` so ``#3 DeltaLag``'s 24-bar lookback window never cross-correlates
      returns across two different tickers sharing a recycled slot.
    """
    n_bars_sp = len(t0_sp500)
    if n_bars_sp == 0 or max_stocks <= 0 or not intervals:
        return DynamicSlotSchedule(
            n_slots=0, swap_cooldown_bars=swap_cooldown_bars, segments=()
        )

    t0_first = float(t0_sp500[0])
    init_active: list[tuple[str, int]] = []
    additions_by_bar: dict[int, list[tuple[float, str, int]]] = {}
    event_bars_set: set[int] = set()

    for tk_raw, eff_start, eff_end in intervals:
        tk = str(tk_raw).strip().upper()
        if not tk or eff_end <= eff_start:
            continue
        b_start = int(np.searchsorted(t0_sp500, eff_start, side="left"))
        b_end = (
            int(np.searchsorted(t0_sp500, eff_end, side="left"))
            if math.isfinite(eff_end)
            else n_bars_sp
        )
        b_end = min(n_bars_sp, b_end)
        if b_start >= n_bars_sp or b_end <= 0 or b_end <= b_start:
            continue
        if eff_start <= t0_first or b_start == 0:
            init_active.append((tk, b_end))
            if 0 < b_end < n_bars_sp:
                event_bars_set.add(b_end)
        else:
            additions_by_bar.setdefault(b_start, []).append((float(eff_start), tk, b_end))
            event_bars_set.add(b_start)
            if 0 < b_end < n_bars_sp:
                event_bars_set.add(b_end)

    # Deduplicate initial active tickers (keeping longest open end bar) & sort alphabetically
    init_map: dict[str, int] = {}
    for tk, b_end in init_active:
        init_map[tk] = max(init_map.get(tk, 0), b_end)
    init_sorted = sorted(init_map.items(), key=lambda kv: kv[0])

    # Active occupant state: slot -> [ticker, bar_lo, b_end, active_lo, is_recycled]
    occupants: dict[int, list[Any]] = {}
    tk_to_active_slot: dict[str, int] = {}
    slot_ever_used = [False] * max_stocks
    pending_queue: list[tuple[float, str, int]] = []
    segments: list[SlotSegment] = []

    for idx_i, (tk, b_end) in enumerate(init_sorted):
        if idx_i < max_stocks:
            occupants[idx_i] = [tk, 0, b_end, 0, False]
            tk_to_active_slot[tk] = idx_i
            slot_ever_used[idx_i] = True
        else:
            pending_queue.append((t0_first, tk, b_end))

    free_slots: list[int] = list(range(min(len(init_sorted), max_stocks), max_stocks))

    for b_now in sorted(event_bars_set):
        if b_now <= 0 or b_now >= n_bars_sp:
            continue

        # 1. Release slots whose occupant exited at b_now
        exiting_slots = [s for s, occ in occupants.items() if int(occ[2]) <= b_now]
        for s in sorted(exiting_slots):
            occ = occupants.pop(s)
            tk_to_active_slot.pop(str(occ[0]), None)
            segments.append(
                SlotSegment(
                    slot=s,
                    ticker=str(occ[0]),
                    bar_lo=int(occ[1]),
                    bar_hi=b_now,
                    active_lo=int(occ[3]),
                    is_recycled=bool(occ[4]),
                )
            )
            free_slots.append(s)
        if exiting_slots:
            free_slots.sort()

        # 2. Drop any queued intervals that already expired by b_now
        if pending_queue:
            pending_queue = [item for item in pending_queue if item[2] > b_now]

        # 3. Enqueue causal additions arriving at b_now
        new_adds = sorted(additions_by_bar.get(b_now, []), key=lambda x: (x[0], x[1]))
        for eff_s, tk, b_end in new_adds:
            if tk in tk_to_active_slot:
                cur_s = tk_to_active_slot[tk]
                occupants[cur_s][2] = max(int(occupants[cur_s][2]), b_end)
                if 0 < b_end < n_bars_sp:
                    event_bars_set.add(b_end)
                continue
            # Also avoid duplicate entries in pending_queue
            already_queued = False
            for q_i, (q_es, q_tk, q_end) in enumerate(pending_queue):
                if q_tk == tk:
                    pending_queue[q_i] = (q_es, q_tk, max(q_end, b_end))
                    already_queued = True
                    break
            if not already_queued:
                pending_queue.append((eff_s, tk, b_end))

        # 4. Assign free slots deterministically (lowest slot index -> FIFO pending addition)
        while free_slots and pending_queue:
            s = free_slots.pop(0)
            _eff_s, tk, b_end = pending_queue.pop(0)
            recycled = slot_ever_used[s]
            slot_ever_used[s] = True
            act_lo = min(b_end, b_now + swap_cooldown_bars) if recycled else b_now
            occupants[s] = [tk, b_now, b_end, act_lo, recycled]
            tk_to_active_slot[tk] = s

    # Flush all occupants still active at end of timeline
    for s in sorted(occupants.keys()):
        occ = occupants[s]
        b_hi = min(n_bars_sp, int(occ[2]))
        if b_hi > int(occ[1]):
            segments.append(
                SlotSegment(
                    slot=s,
                    ticker=str(occ[0]),
                    bar_lo=int(occ[1]),
                    bar_hi=b_hi,
                    active_lo=min(b_hi, int(occ[3])),
                    is_recycled=bool(occ[4]),
                )
            )

    segments.sort(key=lambda seg: (seg.slot, seg.bar_lo))
    n_slots = max((seg.slot + 1 for seg in segments), default=0)
    return DynamicSlotSchedule(
        n_slots=n_slots,
        swap_cooldown_bars=swap_cooldown_bars,
        segments=tuple(segments),
    )


def _fetch_pm_pit_tables_readonly(
    settings: DtSettings,
    min_utc: datetime,
    max_utc: datetime,
) -> dict[str, Any]:
    """Read-only batch extraction from ``public.*`` preserving exact PIT release/score times."""
    if not is_db_reachable(settings):
        return {}

    out: dict[str, Any] = {}
    with connect_readonly(settings) as ro:
        with ro.cursor() as cur:
            # 1. public.regime (asof <= T)
            cur.execute(
                """
                SELECT DISTINCT ON (asof)
                       asof, hmm_calm, hmm_normal, hmm_stress, stress_score
                FROM public.regime
                WHERE asof <= %s
                ORDER BY asof ASC, regime_version DESC
                """,
                (max_utc,),
            )
            reg_rows = cur.fetchall()
            out["regime"] = [
                (
                    r[0].astimezone(UTC).timestamp(),
                    float(r[1] or 0.33),
                    float(r[2] or 0.34),
                    float(r[3] or 0.0),
                    float(r[4] or 0.0),
                )
                for r in reg_rows
            ]

            # 2. public.raw_macro VIXCLS & yields (strictly released_at <= T)
            cur.execute(
                """
                SELECT series_id, released_at, value
                FROM public.raw_macro
                WHERE series_id IN ('VIXCLS', 'DGS10', 'DGS2', 'BAMLH0A0HYM2')
                  AND released_at <= %s
                  AND value IS NOT NULL
                ORDER BY series_id ASC, released_at ASC
                """,
                (max_utc,),
            )
            macro_by_id: dict[str, list[tuple[float, float]]] = {}
            for sid, rel_ts, val in cur.fetchall():
                macro_by_id.setdefault(str(sid), []).append(
                    (rel_ts.astimezone(UTC).timestamp(), float(val))
                )
            out["raw_macro"] = macro_by_id

            # 3. public.articles + PIT-guarded article_relevance & article_digest
            # Raw filing/headline embedding becomes ready at a.released_at (zero LLM lookahead);
            # LLM digest ONLY enters at GREATEST(a.released_at, r.scored_at, d.scored_at).
            cur.execute(
                """
                WITH latest_rel AS (
                    SELECT DISTINCT ON (article_id)
                           article_id, p_relevant, scored_at
                    FROM public.article_relevance
                    WHERE scored_at <= %s
                    ORDER BY article_id, scored_at DESC, version DESC
                ),
                latest_dig AS (
                    SELECT DISTINCT ON (article_id)
                           article_id, tickers, keywords, sentiment, event_type, scored_at
                    FROM public.article_digest
                    WHERE scored_at <= %s
                    ORDER BY article_id, scored_at DESC, version DESC
                )
                SELECT a.article_id,
                       a.released_at,
                       a.source,
                       a.title,
                       a.tickers,
                       r.scored_at,
                       r.p_relevant,
                       d.scored_at,
                       d.sentiment,
                       d.event_type,
                       d.keywords,
                       d.tickers
                FROM public.articles a
                LEFT JOIN latest_rel r ON r.article_id = a.article_id
                LEFT JOIN latest_dig d ON d.article_id = a.article_id
                WHERE a.released_at >= %s
                  AND a.released_at <= %s
                  AND COALESCE(a.source, '') <> 'crypto_archive'
                ORDER BY a.released_at ASC
                """,
                (max_utc, max_utc, min_utc - timedelta(hours=2), max_utc),
            )
            out["articles"] = cur.fetchall()

            # 4. public.index_membership SPX snapshots + public.meta_scores in [min_utc, max_utc]
            pit_floor_utc = min_utc - timedelta(days=45)
            cur.execute(
                """
                SELECT snapshot_at, released_at, ticker
                FROM public.index_membership
                WHERE index_code = 'SPX'
                  AND snapshot_at >= %s
                  AND released_at <= %s
                ORDER BY released_at ASC, ticker ASC
                """,
                (pit_floor_utc, max_utc),
            )
            out["spx_membership"] = cur.fetchall()

            cur.execute(
                """
                SELECT a.ticker, ms.asof, ms.score, ms.conviction, ms.market_risk
                FROM public.meta_scores ms
                INNER JOIN public.assets a ON a.asset_id = ms.asset_id
                WHERE ms.asof >= %s
                  AND ms.asof <= %s
                ORDER BY ms.asof ASC
                """,
                (pit_floor_utc, max_utc),
            )
            out["meta_scores"] = cur.fetchall()

    return out


def _populate_sp500_ticker_year(
    tk_sym: str,
    raw_sub: pd.DataFrame,
    *,
    grid_yr: pd.Series,
    y_min_utc: pd.Timestamp,
    y_max_utc: pd.Timestamp,
    y_lo: int,
    y_hi: int,
    breaks_yr: np.ndarray,
    sess_start_yr: np.ndarray,
    spy_ret_yr: np.ndarray,
    segs_for_tk: Sequence[SlotSegment],
    ticker_tail: dict[str, dict[str, Any]],
    mm_panel: np.ndarray,
    mm_mask: np.ndarray,
    y_ret_mat: np.ndarray,
    y_dvol_mat: np.ndarray,
) -> None:
    """Align one constituent's 1m bars for a single calendar year with trailing carry-over."""
    y_len = y_hi - y_lo
    rel_c = "released_at" if "released_at" in raw_sub.columns else "ts"
    rel_dt = pd.to_datetime(raw_sub[rel_c], utc=True)
    in_yr = (rel_dt >= y_min_utc) & (rel_dt <= y_max_utc)
    sub = raw_sub.loc[in_yr]
    prev_st = ticker_tail.get(tk_sym)
    if sub.empty and prev_st is None:
        return

    fb_px = float(prev_st["last_close"]) if prev_st is not None else 50.0
    al = _align_bars_pit_to_grid(grid_yr, sub, fallback_px=fb_px)
    sc = al["close"]
    so = al["open"]
    sh = al["high"]
    sl_p = al["low"]
    sv = al["volume"]

    sr = np.zeros(y_len, dtype=np.float64)
    if y_len > 1:
        sr[1:] = np.diff(np.log(np.maximum(sc, _EPS)))
        sr[breaks_yr] = np.log(
            np.maximum(sc[breaks_yr], _EPS) / np.maximum(so[breaks_yr], _EPS)
        )
    if y_lo > 0 and prev_st is not None:
        sr[0] = math.log(max(float(sc[0]), _EPS) / max(float(so[0]), _EPS))

    ret_pref = prev_st["ret_tail"] if prev_st is not None else np.zeros(0, dtype=np.float64)
    dvol_pref = prev_st["dvol_tail"] if prev_st is not None else np.zeros(0, dtype=np.float64)
    sr_ext = np.concatenate([ret_pref, sr]) if len(ret_pref) > 0 else sr
    kr = len(ret_pref)
    rm5 = _vec_rolling_mean(sr_ext, 5)[kr:]
    rm15 = _vec_rolling_mean(sr_ext, 15)[kr:]
    rs15 = _vec_rolling_std(sr_ext, 15)[kr:]

    dv_cur = sc * sv
    dv_ext = np.concatenate([dvol_pref, dv_cur]) if len(dvol_pref) > 0 else dv_cur
    kd = len(dvol_pref)
    dvol_390 = _vec_rolling_mean(dv_ext, 390)[kd:]

    ticker_tail[tk_sym] = {
        "last_close": float(sc[-1]),
        "ret_tail": sr_ext[-14:].copy(),
        "dvol_tail": dv_ext[-389:].copy(),
    }

    f_mat = np.zeros((y_len, 10), dtype=np.float32)
    f_mat[:, 0] = sr.astype(np.float32)
    f_mat[:, 1] = rm5.astype(np.float32)
    f_mat[:, 2] = rm15.astype(np.float32)
    f_mat[:, 3] = rs15.astype(np.float32)
    f_mat[:, 4] = np.log(np.maximum(sh, _EPS) / np.maximum(sl_p, _EPS)).astype(np.float32)
    f_mat[:, 5] = np.log(np.maximum(sc, _EPS) / np.maximum(so, _EPS)).astype(np.float32)
    f_mat[:, 6] = np.log1p(np.maximum(sv, 0.0)).astype(np.float32)
    f_mat[:, 7] = np.log(np.maximum(sc, _EPS) / np.maximum(so[sess_start_yr], _EPS)).astype(
        np.float32
    )
    f_mat[:, 8] = (sr - spy_ret_yr).astype(np.float32)
    f_mat[:, 9] = al["exact_bar"].astype(np.float32)

    for seg in segs_for_tk:
        g_lo = max(y_lo, seg.bar_lo)
        g_hi = min(y_hi, seg.bar_hi)
        if g_hi <= g_lo:
            continue
        loc_lo = g_lo - y_lo
        loc_hi = g_hi - y_lo
        mm_panel[g_lo:g_hi, seg.slot, :] = f_mat[loc_lo:loc_hi].astype(np.float16)

        # Enforce 24-bar cooldown mask on recycled slots after a swap
        act_g_lo = max(g_lo, seg.active_lo)
        if act_g_lo < g_hi:
            act_loc_lo = act_g_lo - y_lo
            mm_mask[act_g_lo:g_hi, seg.slot] = True
            y_ret_mat[act_loc_lo:loc_hi, seg.slot] = sr[act_loc_lo:loc_hi].astype(np.float32)
            y_dvol_mat[act_loc_lo:loc_hi, seg.slot] = dvol_390[act_loc_lo:loc_hi].astype(
                np.float32
            )


def build_causal_intraday_cache(
    output_dir: Path | None = None,
    *,
    settings: DtSettings | None = None,
    experiment: Literal["exp030", "exp032"] = "exp032",
    start_date: str | None = None,
    end_date: str | None = None,
    etf_bars_override: Mapping[str, pd.DataFrame] | None = None,
    yahoo_bars_override: Mapping[str, pd.DataFrame] | None = None,
    sp500_2026_dir_override: Path | None = None,
    sp500_by_year_root_override: Path | None = None,
    v2_membership_parquet_override: Path | None = None,
    v2_articles_parquet_override: Path | None = None,
    pm_tables_override: Mapping[str, Any] | None = None,
    force_rebuild: bool = False,
) -> IntradayDatasetCache:
    """Build or load the strictly causal Option B tensor cache in ``processed_dir``."""
    cfg = settings or load_settings()
    bcfg: Exp030BackfillCfg | Exp032BackfillCfg = (
        cfg.data.exp032_backfill if experiment == "exp032" else cfg.data.exp030_backfill
    )
    cache_dir = Path(output_dir) if output_dir is not None else dt_path(bcfg.processed_dir)

    if not force_rebuild and (cache_dir / "meta.json").exists():
        return IntradayDatasetCache(cache_dir, preload_ram=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cal = IntradaySessionCalendar(
        exchange=cfg.data.calendar.exchange,
        flat_by_et=cfg.data.calendar.flat_by_et,
        early_flat_by_et=cfg.data.calendar.early_flat_by_et,
        moc_cutoff_et=cfg.data.calendar.moc_cutoff_et,
    )

    d_start = date.fromisoformat(start_date or bcfg.core_start_date)
    d_end = date.fromisoformat(end_date or bcfg.core_end_date)

    # 1. Build synchronized XNYS 1-minute RTH grid (09:31..15:55 ET, 09:31..12:55 ET early close)
    grid_ts_list: list[datetime] = []
    flat_ts_list: list[datetime] = []
    session_ids_list: list[int] = []
    slot_ids_list: list[int] = []
    session_dates: list[date] = []

    cur_d = d_start
    sess_counter = 0
    while cur_d <= d_end:
        if cal.is_session(cur_d):
            fb_utc = cal.flat_by_utc(cur_d)
            closes = [ts for ts in cal.session_1m_closes_utc(cur_d) if ts <= fb_utc]
            if closes:
                session_dates.append(cur_d)
                for slot_i, ts_c in enumerate(closes):
                    grid_ts_list.append(ts_c)
                    flat_ts_list.append(fb_utc)
                    session_ids_list.append(sess_counter)
                    slot_ids_list.append(slot_i)
                sess_counter += 1
        cur_d += timedelta(days=1)

    n_bars = len(grid_ts_list)
    if n_bars == 0:
        raise ValueError(f"No XNYS trading sessions found in [{d_start}, {d_end}]")

    grid_series = pd.Series(pd.to_datetime(grid_ts_list, utc=True))
    t0_epoch_s = np.asarray([t.timestamp() for t in grid_ts_list], dtype=np.float64)
    flat_epoch_s = np.asarray([t.timestamp() for t in flat_ts_list], dtype=np.float64)
    session_ids = np.asarray(session_ids_list, dtype=np.int32)
    slot_ids = np.asarray(slot_ids_list, dtype=np.int32)

    # 2. Load Core + Sector ETF 1m bars & align strictly causally (released_at <= T)
    core_dir = dt_path(bcfg.core_parquet_dir)
    legacy_core_dir = (
        dt_path(bcfg.legacy_core_parquet_dir)
        if isinstance(bcfg, Exp032BackfillCfg)
        else None
    )
    all_etfs = list(dict.fromkeys([*bcfg.core_etfs, *bcfg.sector_etfs]))
    aligned_etfs: dict[str, dict[str, np.ndarray]] = {}

    for sym in all_etfs:
        if etf_bars_override is not None:
            df_sym = etf_bars_override.get(sym)
        else:
            pfile = core_dir / f"{sym}.parquet"
            if not pfile.exists() and legacy_core_dir is not None:
                alt = legacy_core_dir / f"{sym}.parquet"
                if alt.exists():
                    pfile = alt
            df_sym = pq.read_table(pfile).to_pandas() if pfile.exists() else None
        aligned_etfs[sym] = _align_bars_pit_to_grid(grid_series, df_sym, fallback_px=100.0)

    spy = aligned_etfs["SPY"]
    spy_o, spy_h, spy_l, spy_c = spy["open"], spy["high"], spy["low"], spy["close"]
    spy_v, spy_n = spy["volume"], spy["trade_count"]

    # 3. Load Yahoo 1m futures/VIX bars (strictly released_at <= T) + causal historical proxies
    yahoo_dir = dt_path(bcfg.yahoo_parquet_dir)

    def _load_yahoo_sym(ysym: str) -> pd.DataFrame | None:
        if yahoo_bars_override is not None:
            return yahoo_bars_override.get(ysym)
        safe = ysym.replace("^", "IDX_").replace("=", "_")
        pf = yahoo_dir / f"{safe}.parquet"
        return pq.read_table(pf).to_pandas() if pf.exists() else None

    pm_data = (
        dict(pm_tables_override)
        if pm_tables_override is not None
        else _fetch_pm_pit_tables_readonly(cfg, grid_ts_list[0], grid_ts_list[-1])
    )

    # PIT daily VIXCLS from public.raw_macro (strictly released_at <= T)
    macro_dict: dict[str, list[tuple[float, float]]] = pm_data.get("raw_macro", {})
    vix_pit_macro = np.full(n_bars, 18.0, dtype=np.float64)
    if "VIXCLS" in macro_dict and macro_dict["VIXCLS"]:
        v_ts = np.asarray([x[0] for x in macro_dict["VIXCLS"]], dtype=np.float64)
        v_val = np.asarray([x[1] for x in macro_dict["VIXCLS"]], dtype=np.float64)
        idx_v = np.searchsorted(v_ts, t0_epoch_s, side="right") - 1
        valid_v = idx_v >= 0
        vix_pit_macro[valid_v] = v_val[np.maximum(idx_v, 0)][valid_v]

    # Modulate PIT daily VIX causally intraday via VIXY 1m relative move within session
    vixy_c = aligned_etfs.get("VIXY", spy)["close"]
    sess_start_idx = np.zeros(n_bars, dtype=np.int64)
    sess_breaks = np.flatnonzero(np.diff(session_ids) != 0) + 1
    bounds = np.concatenate([[0], sess_breaks, [n_bars]])
    for b_i in range(len(bounds) - 1):
        sess_start_idx[bounds[b_i] : bounds[b_i + 1]] = bounds[b_i]
    vixy_rel = np.clip(vixy_c / np.maximum(vixy_c[sess_start_idx], _EPS), 0.70, 1.60)
    vix_proxy = np.clip(vix_pit_macro * (vixy_rel**0.60), 9.0, 85.0)

    spy_ret = np.zeros(n_bars, dtype=np.float64)
    if n_bars > 1:
        spy_ret[1:] = np.diff(np.log(np.maximum(spy_c, _EPS)))
        # Suppress overnight gap jumps from polluting 1m intraday return stream on slot 0
        spy_ret[sess_breaks] = np.log(
            np.maximum(spy_c[sess_breaks], _EPS) / np.maximum(spy_o[sess_breaks], _EPS)
        )

    rv_60_ann = _vec_rolling_std(spy_ret, 60) * math.sqrt(252.0 * 390.0) * 100.0
    rv_385_ann = _vec_rolling_std(spy_ret, 385) * math.sqrt(252.0 * 390.0) * 100.0
    vix1d_proxy = np.clip(0.55 * np.maximum(rv_60_ann, 7.0) + 0.45 * vix_proxy, 7.0, 95.0)
    vix9d_proxy = np.clip(0.50 * np.maximum(rv_385_ann, 8.0) + 0.50 * vix_proxy, 8.0, 90.0)

    # Blend real Yahoo 1m bars strictly where closed bar exists within trailing 30m
    def _overlay_yahoo_1m(ysym: str, proxy_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ydf = _load_yahoo_sym(ysym)
        if ydf is None or ydf.empty:
            return proxy_arr, np.zeros(n_bars, dtype=np.float32)
        rel_col = "released_at" if "released_at" in ydf.columns else "ts"
        sub = ydf.copy()
        sub["_rel"] = pd.to_datetime(sub[rel_col], utc=True)
        sub = sub.sort_values("_rel", kind="mergesort").drop_duplicates(
            subset=["_rel"], keep="last"
        )
        merged = pd.merge_asof(
            pd.DataFrame({"_g": grid_series}),
            sub[["_rel", "close"]],
            left_on="_g",
            right_on="_rel",
            direction="backward",
        )
        age_s = (merged["_g"] - merged["_rel"]).dt.total_seconds().to_numpy(dtype=np.float64)
        c_y = merged["close"].to_numpy(dtype=np.float64)
        has_real = (
            np.isfinite(age_s)
            & (age_s >= 0.0)
            & (age_s <= 1800.0)
            & np.isfinite(c_y)
            & (c_y > 0.0)
        )
        blended = np.where(has_real, c_y, proxy_arr)
        return blended, has_real.astype(np.float32)

    ratio = cfg.data.tier_c_free.yahoo.basis_ratio_spy_to_es
    ivv_c = aligned_etfs.get("IVV", spy)["close"]
    voo_c = aligned_etfs.get("VOO", spy)["close"]
    # Normalize IVV to SPY scale using causal rolling ratio so cross-ETF basis tension is nonzero
    ivv_scale = _vec_rolling_mean(spy_c, 120) / np.maximum(_vec_rolling_mean(ivv_c, 120), _EPS)
    voo_scale = _vec_rolling_mean(spy_c, 120) / np.maximum(_vec_rolling_mean(voo_c, 120), _EPS)
    es_proxy = ratio * (0.5 * (ivv_c * ivv_scale + voo_c * voo_scale))

    es_c, yahoo_real_flag = _overlay_yahoo_1m("ES=F", es_proxy)
    zn_c, _ = _overlay_yahoo_1m("ZN=F", aligned_etfs.get("IEF", spy)["close"])
    jpy_c, _ = _overlay_yahoo_1m("6J=F", aligned_etfs.get("FXY", spy)["close"] * 1e-4)
    vix_s, _ = _overlay_yahoo_1m("^VIX", vix_proxy)
    v1d_s, _ = _overlay_yahoo_1m("^VIX1D", vix1d_proxy)
    v9d_s, _ = _overlay_yahoo_1m("^VIX9D", vix9d_proxy)

    # 4. Prior-session Jump-Truncated Bipower Diurnal U-Shape normalizer (strictly sessions < s)
    max_slots = 385
    ret_sess_grid = np.zeros((sess_counter, max_slots), dtype=np.float64)
    valid_slot_mask = slot_ids < max_slots
    ret_sess_grid[session_ids[valid_slot_mask], slot_ids[valid_slot_mask]] = (
        spy_ret[valid_slot_mask]
    )
    _, diurnal_scale_grid = diurnal_bipower_normalize(ret_sess_grid, sessions_window=21)
    diurnal_scale = np.ones(n_bars, dtype=np.float64)
    diurnal_scale[valid_slot_mask] = diurnal_scale_grid[
        session_ids[valid_slot_mask], slot_ids[valid_slot_mask]
    ]
    diurnal_ret = np.clip(spy_ret / np.maximum(diurnal_scale, 1e-6), -8.0, 8.0)

    # 5. Master 48-channel causal feature matrix (SPY 1m primary series)
    log_c = np.log(np.maximum(spy_c, _EPS))
    hl_range = np.log(np.maximum(spy_h, _EPS) / np.maximum(spy_l, _EPS))
    oc_body = np.log(np.maximum(spy_c, _EPS) / np.maximum(spy_o, _EPS))
    log_vol = np.log1p(np.maximum(spy_v, 0.0))

    tffd_035 = apply_tffd_causal(log_c, 0.35)
    tffd_055 = apply_tffd_causal(log_c, 0.55)
    modwt_d, modwt_a = causal_modwt_db4(spy_ret, levels=4)

    rv_5 = _vec_rolling_std(spy_ret, 5)
    rv_15 = _vec_rolling_std(spy_ret, 15)
    rv_60 = _vec_rolling_std(spy_ret, 60)
    mom_5 = _vec_rolling_mean(spy_ret, 5)
    mom_15 = _vec_rolling_mean(spy_ret, 15)
    mom_60 = _vec_rolling_mean(spy_ret, 60)

    zn_ret = np.zeros(n_bars, dtype=np.float64)
    jpy_ret = np.zeros(n_bars, dtype=np.float64)
    hyg_c = aligned_etfs.get("HYG", spy)["close"]
    hyg_ret = np.zeros(n_bars, dtype=np.float64)
    v1d_ret = np.zeros(n_bars, dtype=np.float64)
    if n_bars > 1:
        zn_ret[1:] = np.diff(np.log(np.maximum(zn_c, _EPS)))
        jpy_ret[1:] = np.diff(np.log(np.maximum(jpy_c, _EPS)))
        hyg_ret[1:] = np.diff(np.log(np.maximum(hyg_c, _EPS)))
        v1d_ret[1:] = np.diff(np.log(np.maximum(v1d_s, _EPS)))
        zn_ret[sess_breaks] = 0.0
        jpy_ret[sess_breaks] = 0.0
        hyg_ret[sess_breaks] = 0.0
        v1d_ret[sess_breaks] = 0.0

    # Causal synchronous Hayashi-Yoshida cross-asset correlations (SPY-ZN & SPY-HYG)
    hy_spy_zn = _vec_rolling_corr(spy_ret, zn_ret, window=30)
    hy_spy_hyg = _vec_rolling_corr(spy_ret, hyg_ret, window=30)

    fdispen = _vec_causal_fdispen(spy_ret, window=30, classes=6, emb_dim=2)
    rsig = _vec_causal_levy_rsig(
        np.column_stack([spy_ret, diurnal_ret * 1e-3, zn_ret, v1d_ret]), window=15
    )

    # 11 GICS sector 1m returns -> Bures-Wasserstein velocity & Absorption Ratio
    sec_cols: list[np.ndarray] = []
    for s_etf in bcfg.sector_etfs[:11]:
        sc = aligned_etfs.get(s_etf, spy)["close"]
        sr = np.zeros(n_bars, dtype=np.float64)
        if n_bars > 1:
            sr[1:] = np.diff(np.log(np.maximum(sc, _EPS)))
            sr[sess_breaks] = 0.0
        sec_cols.append(sr)
    while len(sec_cols) < 11:
        sec_cols.append(spy_ret)
    sec_mat = np.column_stack(sec_cols[:11])
    bures = _vec_causal_bures_manifold(sec_mat, window=30)

    basis = compute_es_spy_basis_zscore(es_c, spy_c, basis_ratio=ratio)
    vix_ts = compute_vix1d_term_structure(v1d_s, vix_s, v9d_s, grid_ts_list)
    clocks = compute_countdown_clocks(grid_ts_list, calendar=cal)

    # Per-session cumulative return from 09:30 ET open -> causal LETF EOD rebalancing flow
    sess_open_px = np.maximum(spy_o[sess_start_idx], _EPS)
    cum_ret_open = np.log(np.maximum(spy_c, _EPS) / sess_open_px)
    letf_flow = compute_letf_rebalance_flow(cum_ret_open, clocks["minutes_to_1550_moc"])
    edge_spread = compute_abdi_ranaldo_edge_spread(spy_o, spy_h, spy_l, spy_c, window=20)
    fcix_corr, fcix_disp = _vec_fcix_dispersion(sec_mat, window=15)

    # 6. Build 21-ETF/sector cross-sectionally z-scored panel (T, N_etf, 10)
    n_etf = len(all_etfs)
    etf_raw = np.zeros((n_bars, n_etf, 10), dtype=np.float32)
    for e_i, sym in enumerate(all_etfs):
        ed = aligned_etfs[sym]
        ec = ed["close"]
        eo = ed["open"]
        eh = ed["high"]
        el = ed["low"]
        ev = ed["volume"]
        er = np.zeros(n_bars, dtype=np.float64)
        if n_bars > 1:
            er[1:] = np.diff(np.log(np.maximum(ec, _EPS)))
            er[sess_breaks] = np.log(
                np.maximum(ec[sess_breaks], _EPS) / np.maximum(eo[sess_breaks], _EPS)
            )
        etf_raw[:, e_i, 0] = er.astype(np.float32)
        etf_raw[:, e_i, 1] = _vec_rolling_mean(er, 5).astype(np.float32)
        etf_raw[:, e_i, 2] = _vec_rolling_mean(er, 15).astype(np.float32)
        etf_raw[:, e_i, 3] = _vec_rolling_std(er, 15).astype(np.float32)
        etf_raw[:, e_i, 4] = np.log(np.maximum(eh, _EPS) / np.maximum(el, _EPS)).astype(np.float32)
        etf_raw[:, e_i, 5] = np.log(np.maximum(ec, _EPS) / np.maximum(eo, _EPS)).astype(np.float32)
        etf_raw[:, e_i, 6] = np.log1p(np.maximum(ev, 0.0)).astype(np.float32)
        etf_raw[:, e_i, 7] = np.log(
            np.maximum(ec, _EPS) / np.maximum(eo[sess_start_idx], _EPS)
        ).astype(np.float32)
        etf_raw[:, e_i, 8] = (er - spy_ret).astype(np.float32)
        etf_raw[:, e_i, 9] = ed["exact_bar"].astype(np.float32)

    # Cross-sectionally z-score each bar independently (zero cross-time leakage)
    mu_e = np.mean(etf_raw[:, :, :9], axis=1, keepdims=True)
    sd_e = np.std(etf_raw[:, :, :9], axis=1, keepdims=True)
    etf_z = np.zeros_like(etf_raw)
    etf_z[:, :, :9] = np.clip(
        np.where(sd_e > 1e-8, (etf_raw[:, :, :9] - mu_e) / np.maximum(sd_e, 1e-8), 0.0),
        -3.0,
        3.0,
    )
    etf_z[:, :, 9] = etf_raw[:, :, 9]
    etf_panel = etf_z.astype(np.float16)

    # 7. Build multi-year 500-stock S&P 500 1m memmap panel + FCIX 500-stock dispersion override
    sp500_start_ts = datetime.fromisoformat(f"{bcfg.sp500_start_date}T00:00:00+00:00").timestamp()
    idx_sp500_arr = np.flatnonzero(t0_epoch_s >= sp500_start_ts)

    n_sp500_slot_swaps = 0
    if len(idx_sp500_arr) > 0:
        idx_sp500_start = int(idx_sp500_arr[0])
        n_sp500_bars = int(n_bars - idx_sp500_start)
        grid_sp500 = grid_series.iloc[idx_sp500_start:].reset_index(drop=True)
        t0_sp500 = t0_epoch_s[idx_sp500_start:]
        sess_sp500 = session_ids[idx_sp500_start:]
        bar_years_sp = np.asarray(
            [grid_ts_list[idx_sp500_start + k].year for k in range(n_sp500_bars)],
            dtype=np.int32,
        )
        sp_years = [int(y) for y in np.unique(bar_years_sp)]

        # Discover year-partitioned shards (2020..2025/2026) + legacy 2026 shard directory
        files_by_year: dict[int, list[Path]] = {}
        if sp500_by_year_root_override is not None:
            by_yr_root: Path | None = Path(sp500_by_year_root_override)
        elif isinstance(bcfg, Exp032BackfillCfg):
            by_yr_root = dt_path(bcfg.sp500_parquet_root)
        else:
            by_yr_root = None

        if by_yr_root is not None and by_yr_root.exists():
            for yr in sp_years:
                ydir = by_yr_root / str(yr)
                if ydir.exists():
                    yfiles = visible_files(ydir, "batch_*.parquet")
                    if yfiles:
                        files_by_year[yr] = yfiles

        if sp500_2026_dir_override is not None:
            ov_dir = Path(sp500_2026_dir_override)
            ov_files = visible_files(ov_dir, "batch_*.parquet") if ov_dir.exists() else []
            if ov_files:
                for yr in sp_years:
                    if yr not in files_by_year or yr == 2026:
                        files_by_year[yr] = ov_files
        else:
            leg_dir = (
                dt_path(bcfg.legacy_sp500_2026_dir)
                if isinstance(bcfg, Exp032BackfillCfg)
                else dt_path(bcfg.sp500_parquet_dir)
            )
            if leg_dir.exists():
                leg_files = visible_files(leg_dir, "batch_*.parquet")
                if leg_files:
                    if isinstance(bcfg, Exp032BackfillCfg):
                        if 2026 in sp_years and 2026 not in files_by_year:
                            files_by_year[2026] = leg_files
                    else:
                        for yr in sp_years:
                            files_by_year.setdefault(yr, leg_files)

        has_any_sp500_files = any(bool(fl) for fl in files_by_year.values())
    else:
        idx_sp500_start = n_bars
        n_sp500_bars = 0
        has_any_sp500_files = False

    if n_sp500_bars > 0 and has_any_sp500_files:
        max_stocks = cfg.models.deltalag.max_stocks
        cooldown_bars = cfg.models.deltalag.lookback_bars

        if v2_membership_parquet_override is not None:
            v2_mem_path: Path | None = Path(v2_membership_parquet_override)
        elif (
            experiment == "exp032"
            and pm_tables_override is None
            and isinstance(bcfg, Exp032BackfillCfg)
        ):
            v2_mem_path = dt_path(bcfg.v2_membership_parquet)
        else:
            v2_mem_path = None

        pit_intervals = _load_pit_membership_intervals(
            v2_mem_path, pm_data.get("spx_membership", [])
        )
        if pit_intervals:
            schedule = allocate_dynamic_pit_slots(
                t0_sp500,
                pit_intervals,
                max_stocks=max_stocks,
                swap_cooldown_bars=cooldown_bars,
            )
        else:
            # Fallback when no membership tables are supplied: alphabetical unique shard tickers
            present_tks: set[str] = set()
            seen_files: set[Path] = set()
            for fl in files_by_year.values():
                for bf in fl:
                    if bf in seen_files:
                        continue
                    seen_files.add(bf)
                    tbl_m = pq.read_table(bf, columns=["ticker"])
                    for tk_v in tbl_m.column("ticker").unique().to_pylist():
                        if tk_v:
                            present_tks.add(str(tk_v).strip().upper())
            static_segs = tuple(
                SlotSegment(
                    slot=i,
                    ticker=tk,
                    bar_lo=0,
                    bar_hi=n_sp500_bars,
                    active_lo=0,
                    is_recycled=False,
                )
                for i, tk in enumerate(sorted(present_tks)[:max_stocks])
            )
            schedule = DynamicSlotSchedule(
                n_slots=len(static_segs),
                swap_cooldown_bars=cooldown_bars,
                segments=static_segs,
            )

        n_sp500 = schedule.n_slots
        n_sp500_slot_swaps = sum(1 for seg in schedule.segments if seg.is_recycled)

        if n_sp500 > 0:
            mm_panel = np.memmap(
                cache_dir / "sp500_panel.mmap",
                dtype=np.float16,
                mode="w+",
                shape=(n_sp500_bars, n_sp500, 10),
            )
            mm_mask = np.memmap(
                cache_dir / "sp500_mask.mmap",
                dtype=np.bool_,
                mode="w+",
                shape=(n_sp500_bars, n_sp500),
            )
            mm_weights = np.memmap(
                cache_dir / "sp500_weights.mmap",
                dtype=np.float32,
                mode="w+",
                shape=(n_sp500_bars, n_sp500),
            )
            mm_priors = np.memmap(
                cache_dir / "sp500_priors.mmap",
                dtype=np.float16,
                mode="w+",
                shape=(n_sp500_bars, n_sp500, 3),
            )
            mm_panel[:] = 0
            mm_mask[:] = False
            mm_weights[:] = 0.0
            mm_priors[:] = 0

            # Pre-index PIT meta_scores by ticker (asof <= T)
            ms_by_tk: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            meta_rows = pm_data.get("meta_scores", [])
            if meta_rows:
                raw_ms: dict[str, list[tuple[float, float, float, float]]] = {}
                for tk_m, asof_dt, sc_v, conv_v, mr_v in meta_rows:
                    raw_ms.setdefault(str(tk_m).strip().upper(), []).append(
                        (
                            asof_dt.astimezone(UTC).timestamp(),
                            float(sc_v or 0.0),
                            float(conv_v or 0.0),
                            float(mr_v or 0.0),
                        )
                    )
                for tk_m, entries in raw_ms.items():
                    entries_s = sorted(entries, key=lambda e: e[0])
                    ms_by_tk[tk_m] = (
                        np.asarray([e[0] for e in entries_s], dtype=np.float64),
                        np.asarray([e[1:] for e in entries_s], dtype=np.float32),
                    )

            # Year-by-year streaming build with 390-bar carry-over buffer (< 2 GB peak RAM!)
            ticker_tail: dict[str, dict[str, Any]] = {}
            prev_fcix_tail = np.zeros((0, n_sp500), dtype=np.float32)

            for yr in sp_years:
                yr_idx = np.flatnonzero(bar_years_sp == yr)
                if len(yr_idx) == 0:
                    continue
                y_lo = int(yr_idx[0])
                y_hi = int(yr_idx[-1]) + 1
                y_len = y_hi - y_lo

                grid_yr = grid_sp500.iloc[y_lo:y_hi].reset_index(drop=True)
                t0_yr = t0_sp500[y_lo:y_hi]
                sess_yr = sess_sp500[y_lo:y_hi]
                breaks_yr = np.flatnonzero(np.diff(sess_yr) != 0) + 1
                sess_start_yr = np.zeros(y_len, dtype=np.int64)
                b_yr = np.concatenate([[0], breaks_yr, [y_len]])
                for bi in range(len(b_yr) - 1):
                    sess_start_yr[b_yr[bi] : b_yr[bi + 1]] = b_yr[bi]

                spy_ret_yr = spy_ret[idx_sp500_start + y_lo : idx_sp500_start + y_hi]

                segs_yr_by_tk: dict[str, list[SlotSegment]] = {}
                for seg in schedule.segments:
                    if seg.bar_lo < y_hi and seg.bar_hi > y_lo:
                        segs_yr_by_tk.setdefault(seg.ticker, []).append(seg)

                y_ret_mat = np.zeros((y_len, n_sp500), dtype=np.float32)
                y_dvol_mat = np.zeros((y_len, n_sp500), dtype=np.float32)
                yr_files = files_by_year.get(yr, [])

                tk_to_files: dict[str, list[Path]] = {}
                for bf in yr_files:
                    tbl_tks = pq.read_table(bf, columns=["ticker"])
                    if tbl_tks.num_rows == 0:
                        continue
                    for tk_v in tbl_tks.column("ticker").unique().to_pylist():
                        if not tk_v:
                            continue
                        tk_u = str(tk_v).strip().upper()
                        if tk_u in segs_yr_by_tk:
                            tk_to_files.setdefault(tk_u, []).append(bf)

                y_max_utc = grid_yr.iloc[-1]
                y_min_utc = grid_yr.iloc[0] - pd.Timedelta(days=10)

                multi_file_tks = {tk_u for tk_u, fls in tk_to_files.items() if len(fls) > 1}
                for bf in yr_files:
                    df_b = pq.read_table(bf).to_pandas()
                    if df_b.empty:
                        continue
                    for tk_raw, sub_df in df_b.groupby("ticker"):
                        tk_u = str(tk_raw).strip().upper()
                        if tk_u in segs_yr_by_tk and tk_u not in multi_file_tks:
                            _populate_sp500_ticker_year(
                                tk_u,
                                sub_df,
                                grid_yr=grid_yr,
                                y_min_utc=y_min_utc,
                                y_max_utc=y_max_utc,
                                y_lo=y_lo,
                                y_hi=y_hi,
                                breaks_yr=breaks_yr,
                                sess_start_yr=sess_start_yr,
                                spy_ret_yr=spy_ret_yr,
                                segs_for_tk=segs_yr_by_tk[tk_u],
                                ticker_tail=ticker_tail,
                                mm_panel=mm_panel,
                                mm_mask=mm_mask,
                                y_ret_mat=y_ret_mat,
                                y_dvol_mat=y_dvol_mat,
                            )
                    del df_b

                for tk_u in sorted(multi_file_tks):
                    parts = [
                        pq.read_table(bf, filters=[("ticker", "==", tk_u)]).to_pandas()
                        for bf in tk_to_files[tk_u]
                    ]
                    merged_tk = pd.concat([p for p in parts if not p.empty], ignore_index=True)
                    if not merged_tk.empty:
                        _populate_sp500_ticker_year(
                            tk_u,
                            merged_tk,
                            grid_yr=grid_yr,
                            y_min_utc=y_min_utc,
                            y_max_utc=y_max_utc,
                            y_lo=y_lo,
                            y_hi=y_hi,
                            breaks_yr=breaks_yr,
                            sess_start_yr=sess_start_yr,
                            spy_ret_yr=spy_ret_yr,
                            segs_for_tk=segs_yr_by_tk[tk_u],
                            ticker_tail=ticker_tail,
                            mm_panel=mm_panel,
                            mm_mask=mm_mask,
                            y_ret_mat=y_ret_mat,
                            y_dvol_mat=y_dvol_mat,
                        )

                # Prune carry-over buffer to tickers still active at end of year yr
                still_active_tks = {
                    seg.ticker for seg in schedule.segments if seg.bar_lo < y_hi <= seg.bar_hi
                }
                ticker_tail = {
                    k: v for k, v in ticker_tail.items() if k in still_active_tks
                }

                # Cross-sectionally z-score columns 0..7 per bar across active PIT constituents
                chunk_sp = 4096
                for st in range(y_lo, y_hi, chunk_sp):
                    en = min(y_hi, st + chunk_sp)
                    blk = np.asarray(mm_panel[st:en, :, :8], dtype=np.float32)
                    mk = np.asarray(mm_mask[st:en], dtype=bool)[:, :, None]
                    cnt = np.maximum(np.sum(mk, axis=1, keepdims=True), 1.0)
                    mu = np.sum(np.where(mk, blk, 0.0), axis=1, keepdims=True) / cnt
                    var = np.sum(np.where(mk, (blk - mu) ** 2, 0.0), axis=1, keepdims=True) / cnt
                    sd = np.sqrt(np.maximum(var, 1e-12))
                    z_blk = np.where(mk & (sd > 1e-6), np.clip((blk - mu) / sd, -3.0, 3.0), 0.0)
                    mm_panel[st:en, :, :8] = z_blk.astype(np.float16)

                # Causal liquidity/cap weights normalized strictly per bar
                mk_yr = np.asarray(mm_mask[y_lo:y_hi], dtype=bool)
                w_raw = np.where(mk_yr, np.maximum(y_dvol_mat, 1.0), 0.0)
                w_sum = np.maximum(np.sum(w_raw, axis=1, keepdims=True), 1e-8)
                mm_weights[y_lo:y_hi] = (w_raw / w_sum).astype(np.float32)

                # Apply PIT meta_scores priors per segment (asof <= T)
                if ms_by_tk:
                    for seg in schedule.segments:
                        if seg.bar_lo >= y_hi or seg.bar_hi <= y_lo:
                            continue
                        ms_pair = ms_by_tk.get(seg.ticker)
                        if ms_pair is None:
                            continue
                        e_ts, e_vals = ms_pair
                        g_lo = max(y_lo, seg.bar_lo)
                        g_hi = min(y_hi, seg.bar_hi)
                        seg_t0 = t0_yr[g_lo - y_lo : g_hi - y_lo]
                        p_idx = np.searchsorted(e_ts, seg_t0, side="right") - 1
                        has_p = p_idx >= 0
                        if np.any(has_p):
                            vals_p = np.clip(e_vals[np.maximum(p_idx, 0)], -3.0, 3.0)
                            pri_sl = np.asarray(mm_priors[g_lo:g_hi, seg.slot, :], dtype=np.float32)
                            pri_sl[has_p] = vals_p[has_p]
                            mm_priors[g_lo:g_hi, seg.slot, :] = pri_sl.astype(np.float16)
                            p8 = np.asarray(mm_panel[g_lo:g_hi, seg.slot, 8], dtype=np.float32)
                            p9 = np.asarray(mm_panel[g_lo:g_hi, seg.slot, 9], dtype=np.float32)
                            p8[has_p] = vals_p[has_p, 0]
                            p9[has_p] = vals_p[has_p, 1]
                            mm_panel[g_lo:g_hi, seg.slot, 8] = p8.astype(np.float16)
                            mm_panel[g_lo:g_hi, seg.slot, 9] = p9.astype(np.float16)

                # Upgrade FCIX dispersion/correlation seamlessly across year boundaries
                if np.any(mk_yr):
                    ret_fcix = (
                        np.vstack([prev_fcix_tail, y_ret_mat])
                        if len(prev_fcix_tail) > 0
                        else y_ret_mat
                    )
                    kf = len(prev_fcix_tail)
                    fc_y, fd_y = _vec_fcix_dispersion(ret_fcix, window=15)
                    fc_y = fc_y[kf:]
                    fd_y = fd_y[kf:]
                    has_spx_bar = np.sum(mk_yr, axis=1) >= 2
                    abs_lo = idx_sp500_start + y_lo
                    abs_hi = idx_sp500_start + y_hi
                    fcix_corr[abs_lo:abs_hi] = np.where(
                        has_spx_bar, fc_y, fcix_corr[abs_lo:abs_hi]
                    )
                    fcix_disp[abs_lo:abs_hi] = np.where(
                        has_spx_bar, fd_y, fcix_disp[abs_lo:abs_hi]
                    )
                    prev_fcix_tail = ret_fcix[-14:].copy()

            mm_panel.flush()
            mm_mask.flush()
            mm_weights.flush()
            mm_priors.flush()
        else:
            idx_sp500_start = n_bars
            n_sp500_bars = 0
            n_sp500 = 0
    else:
        idx_sp500_start = n_bars
        n_sp500_bars = 0
        n_sp500 = 0

    # Assemble 48-channel master_feats matching FeaturePipeline layout
    cols_48 = [
        spy_ret,                                    # 0: 1m log return
        hl_range,                                   # 1
        oc_body,                                    # 2
        log_vol,                                    # 3
        tffd_035,                                   # 4
        tffd_055,                                   # 5
        modwt_d[0],                                 # 6
        modwt_d[1],                                 # 7
        modwt_d[2],                                 # 8
        modwt_d[3],                                 # 9
        modwt_a,                                    # 10
        rv_5,                                       # 11
        rv_15,                                      # 12
        rv_60,                                      # 13
        mom_5,                                      # 14
        mom_15,                                     # 15
        mom_60,                                     # 16
        diurnal_ret * 1e-3,                         # 17: bipower diurnal-normalized return
        zn_ret,                                     # 18
        jpy_ret,                                    # 19
        v1d_ret,                                    # 20
        fdispen,                                    # 21
        rsig[:, 0],                                 # 22
        rsig[:, 1],                                 # 23
        rsig[:, 2],                                 # 24
        rsig[:, 3],                                 # 25
        rsig[:, 4],                                 # 26
        rsig[:, 5],                                 # 27
        bures["bures_velocity"],                    # 28
        bures["absorption_ratio"],                  # 29
        bures["top_eig_share"],                     # 30
        basis["basis_zscore"],                      # 31
        vix_ts["vix1d_unfrozen_ratio"],             # 32
        vix_ts["vix9d_vix_ratio"],                  # 33
        vix_ts["vix1d_frozen_flag"].astype(np.float64),  # 34
        fcix_corr,                                  # 35
        fcix_disp,                                  # 36
        letf_flow,                                  # 37
        edge_spread,                                # 38
        clocks["minutes_to_macro"] / 390.0,         # 39
        clocks["minutes_to_1550_moc"] / 390.0,      # 40
        clocks["minutes_to_1555_flat"] / 390.0,     # 41
        cum_ret_open,                               # 42
        hy_spy_zn,                                  # 43: causal HY SPY-ZN corr
        _vec_rolling_slope(log_c, 5),               # 44
        _vec_rolling_slope(log_c, 30),              # 45
        _vec_rolling_slope(log_c, 120),             # 46
        np.log(np.maximum(vix_s, 1.0)) + 0.1 * hy_spy_hyg,  # 47
    ]
    master_feats = np.nan_to_num(
        np.column_stack(cols_48), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    # 8. Build 24-dim MacroRegime state with PIT public.regime (asof <= T) + proxy indicator
    hmm_calm = np.full(n_bars, 0.33, dtype=np.float32)
    hmm_stress = np.zeros(n_bars, dtype=np.float32)
    stress_score = np.zeros(n_bars, dtype=np.float32)
    reg_list = pm_data.get("regime", [])
    if reg_list:
        r_ts = np.asarray([r[0] for r in reg_list], dtype=np.float64)
        r_calm = np.asarray([r[1] for r in reg_list], dtype=np.float32)
        r_str = np.asarray([r[3] for r in reg_list], dtype=np.float32)
        r_sc = np.asarray([r[4] for r in reg_list], dtype=np.float32)
        r_idx = np.searchsorted(r_ts, t0_epoch_s, side="right") - 1
        r_ok = r_idx >= 0
        hmm_calm[r_ok] = r_calm[np.maximum(r_idx, 0)][r_ok]
        hmm_stress[r_ok] = r_str[np.maximum(r_idx, 0)][r_ok]
        stress_score[r_ok] = r_sc[np.maximum(r_idx, 0)][r_ok]

    macro_cols = [
        master_feats[:, 44],
        master_feats[:, 45],
        master_feats[:, 46],
        master_feats[:, 11],
        master_feats[:, 12],
        master_feats[:, 13],
        master_feats[:, 21],
        master_feats[:, 28],
        master_feats[:, 29],
        master_feats[:, 31],
        master_feats[:, 32],
        master_feats[:, 33],
        master_feats[:, 34],
        master_feats[:, 35],
        master_feats[:, 36],
        master_feats[:, 37],
        master_feats[:, 38],
        master_feats[:, 39],
        master_feats[:, 40],
        master_feats[:, 41],
        hmm_calm,
        hmm_stress,
        stress_score,
        yahoo_real_flag,  # explicit real vs causal-proxy indicator
    ]
    macro_states = np.nan_to_num(
        np.column_stack(macro_cols), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    # 9. Tier C intraday decaying VCRB/PoC Bid/Ask liquidity walls & LOB/MBO tensors
    spy_tick = cfg.rl_train.contracts["SPY"].tick_size
    (
        bid_walls,
        ask_walls,
        lob_frames,
        bar_ev_types,
        bar_ev_cont,
        slow_stats,
        bid_px,
        ask_px,
    ) = _build_tier_c_vcrb_walls_and_events(
        spy_o,
        spy_h,
        spy_l,
        spy_c,
        spy_v,
        spy_n,
        edge_spread,
        session_ids,
        clocks["minutes_to_1555_flat"],
        tick_size=spy_tick,
        halflife_min=cfg.features.book_adapter.vcrb_decay_halflife_min,
    )

    spy_ohlcv = np.column_stack(
        [spy_o, spy_h, spy_l, spy_c, spy_v, bid_px, ask_px]
    ).astype(np.float32)

    # 10. Strictly PIT news embeddings & trailing 60-minute event lookup for #9 CGCMA
    news_dim = cfg.models.cgcma.news_emb_dim
    max_ev = cfg.models.cgcma.max_events
    raw_art_rows = pm_data.get("articles", [])

    # Each event record: (ready_epoch_s, embedding_vec)
    pit_events: list[tuple[float, np.ndarray]] = []
    seen_dedup_keys: set[tuple[int, str]] = set()
    for row in raw_art_rows:
        (
            _aid,
            rel_at,
            src,
            title,
            a_tickers,
            r_scored_at,
            p_rel,
            d_scored_at,
            d_sent,
            d_evt,
            d_kw,
            d_tickers,
        ) = row
        rel_ep = rel_at.astimezone(UTC).timestamp()
        if rel_ep > t0_epoch_s[-1]:
            continue
        title_s = str(title or "")
        seen_dedup_keys.add((int(round(rel_ep)), title_s[:64].strip().lower()))
        tk_a = list(a_tickers or [])
        # Raw headline/8-K event available immediately at a.released_at (zero LLM lookahead!)
        pit_events.append(
            (rel_ep, _title_lexical_embedding(title_s, str(src or ""), tk_a, news_dim))
        )
        # LLM digest event ONLY enters stream at GREATEST(a.released_at, r.scored_at, d.scored_at)
        if r_scored_at is not None and d_scored_at is not None:
            ready_ep = max(
                rel_ep,
                r_scored_at.astimezone(UTC).timestamp(),
                d_scored_at.astimezone(UTC).timestamp(),
            )
            if ready_ep <= t0_epoch_s[-1]:
                tk_d = list(d_tickers or tk_a)
                emb_d = encode_news_digest_embedding(
                    keywords=list(d_kw or []),
                    sentiment=float(d_sent or 0.0),
                    event_type=str(d_evt or src or "news"),
                    p_relevant=float(p_rel if p_rel is not None else 0.5),
                    tickers=tk_d,
                    dim=news_dim,
                )
                pit_events.append((ready_ep, emb_d))

    # Merge & deduplicate C5-audited v2 PIT articles/8-Ks/FOMC statements (known_time <= T)
    if v2_articles_parquet_override is not None:
        v2_art_path: Path | None = Path(v2_articles_parquet_override)
    elif (
        experiment == "exp032"
        and pm_tables_override is None
        and isinstance(bcfg, Exp032BackfillCfg)
    ):
        v2_art_path = dt_path(bcfg.v2_articles_parquet)
    else:
        v2_art_path = None

    n_v2_pit_events = 0
    if v2_art_path is not None and v2_art_path.exists():
        v2_events = _stream_v2_pit_articles(
            v2_art_path,
            min_known_ep=float(t0_epoch_s[0]) - 86400.0,
            max_known_ep=float(t0_epoch_s[-1]),
            news_dim=news_dim,
            seen_dedup_keys=seen_dedup_keys,
        )
        n_v2_pit_events = len(v2_events)
        pit_events.extend(v2_events)

    pit_events.sort(key=lambda pair: pair[0])
    unique_news_embs = np.zeros((len(pit_events) + 1, news_dim), dtype=np.float32)
    news_event_idx = np.full((n_bars, max_ev), -1, dtype=np.int32)
    news_dt_sec = np.zeros((n_bars, max_ev), dtype=np.float32)

    if pit_events:
        ev_times = np.asarray([e[0] for e in pit_events], dtype=np.float64)
        unique_news_embs[1:] = np.stack([e[1] for e in pit_events], axis=0)

        # Fully vectorized trailing 60-minute PIT event lookup: ev_times in [T - 3600, T]
        lookback_s = 3600.0
        right_bounds = np.searchsorted(ev_times, t0_epoch_s, side="right")
        left_bounds = np.searchsorted(ev_times, t0_epoch_s - lookback_s, side="left")
        for k_ev in range(max_ev):
            cand_idx = right_bounds - 1 - k_ev
            valid_k = cand_idx >= left_bounds
            if not np.any(valid_k):
                break
            chosen_ev = cand_idx[valid_k]
            news_event_idx[valid_k, k_ev] = chosen_ev.astype(np.int32)
            news_dt_sec[valid_k, k_ev] = np.maximum(
                0.0, t0_epoch_s[valid_k] - ev_times[chosen_ev]
            ).astype(np.float32)

    # 11. Compute 15:55 ET / 12:55 ET-capped Triple-Barrier Labels & forward targets
    spreads_px = np.maximum(ask_px - bid_px, spy_tick)
    targets = _compute_vectorized_targets(
        spy_c,
        spreads_px,
        t0_epoch_s,
        flat_epoch_s,
        horizon_min=cfg.features.labels.horizon_min,
        pt_vol_mult=cfg.features.labels.pt_vol_mult,
        sl_vol_mult=cfg.features.labels.sl_vol_mult,
        min_barrier_ticks=cfg.features.labels.min_barrier_ticks,
        tick_size=spy_tick,
        vol_ewma_span_min=cfg.features.labels.vol_ewma_span_min,
    )

    # 12. Persist all arrays to cache_dir
    np.save(cache_dir / "t0_epoch_s.npy", t0_epoch_s)
    np.save(cache_dir / "t1_epoch_s.npy", targets["t1_epoch_s"])
    np.save(cache_dir / "session_ids.npy", session_ids)
    np.save(cache_dir / "spy_ohlcv.npy", spy_ohlcv)
    np.save(cache_dir / "master_feats.npy", master_feats)
    np.save(cache_dir / "macro_states.npy", macro_states)
    np.save(cache_dir / "bid_walls.npy", bid_walls)
    np.save(cache_dir / "ask_walls.npy", ask_walls)
    np.save(cache_dir / "lob_frames.npy", lob_frames)
    np.save(cache_dir / "bar_event_types.npy", bar_ev_types)
    np.save(cache_dir / "bar_event_cont.npy", bar_ev_cont)
    np.save(cache_dir / "slow_stats.npy", slow_stats)
    np.save(cache_dir / "unique_news_embs.npy", unique_news_embs)
    np.save(cache_dir / "news_event_idx.npy", news_event_idx)
    np.save(cache_dir / "news_dt_sec.npy", news_dt_sec)
    np.save(cache_dir / "etf_panel.npy", etf_panel)
    np.save(cache_dir / "tbl_labels.npy", targets["tbl_labels"])
    np.save(cache_dir / "tbl_realized_ret.npy", targets["tbl_realized_ret"])
    np.save(cache_dir / "uniqueness_weights.npy", targets["uniqueness_weights"])
    np.save(cache_dir / "sweep_labels.npy", targets["sweep_labels"])
    np.save(cache_dir / "tlob_labels.npy", targets["tlob_labels"])
    np.save(cache_dir / "fwd_1m_rets_15.npy", targets["fwd_1m_rets_15"])
    np.save(cache_dir / "fwd_cum_ticks_15.npy", targets["fwd_cum_ticks_15"])

    feat_ver = "dt_tier_c_v2_exp032" if experiment == "exp032" else "dt_tier_c_v1_exp030"
    meta = {
        "experiment": experiment,
        "feature_version": feat_ver,
        "start_date": d_start.isoformat(),
        "end_date": d_end.isoformat(),
        "n_sessions": int(sess_counter),
        "n_bars": int(n_bars),
        "idx_sp500_start": int(idx_sp500_start),
        "n_sp500_bars": int(n_sp500_bars),
        "idx_2026_start": int(idx_sp500_start),
        "n_2026_bars": int(n_sp500_bars),
        "n_sp500": int(n_sp500),
        "n_sp500_slot_swaps": int(n_sp500_slot_swaps),
        "n_etf_panel": int(n_etf),
        "n_pit_news_events": int(len(pit_events)),
        "n_v2_pit_news_events": int(n_v2_pit_events),
        "yahoo_real_bars": int(np.sum(yahoo_real_flag > 0.5)),
    }
    (cache_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    return IntradayDatasetCache(cache_dir, preload_ram=True)
