"""Phase 9b CNN #2 vote model: Asset Ã— PIT closed-vocab keyword table (D-083).

Builds a 5-channel 2D tensor ``(5, H=N_assets, W=M_keywords)`` over a rolling ``window_days``
window (default 5 days) from filtered news/article digests:
  - ch 0: ``article_count``
  - ch 1: ``sentiment_weighted_count``
  - ch 2: ``tfidf_sum``
  - ch 3: ``max_abs_sentiment``
  - ch 4: ``recency_weighted_count``

Rows are ordered with equity assets sorted by ``(gics_sector, ticker)`` followed by a crypto
block appended below (when ``include_crypto_rows=True``). A ``market_flag`` input
(``0.0`` = equity, ``1.0`` = crypto) conditions the classification head so a single model
produces both ``equity`` and ``crypto`` 3-class market-level softmax votes.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qt.common.config import ModelSettings, ResourcesCfg, VoteCnn2Cfg
from qt.models.train.calibrate import fit_temperature
from qt.models.train.device import DevicePlan
from qt.models.train.resources import ResourceError, in_blackout
from qt.models.train.split import Inner
from qt.models.train.streaming import (
    FittedStreaming,
    StreamingDataset,
    StreamingScaler,
    _apply_scaler,
    _default_extract,
    _forward_model,
    _maybe_compile_streaming,
    _set_seed,
    _to_device,
)
from qt.models.votes.cnn1 import (
    _compute_class_weights,
    _forward_model_aux,
    _TemporalResBlock1d,
    cnn1_vote_loss,
    masked_aux_huber_loss,
)
from qt.models.votes.data import VotePanel

CNN2_NUM_CHANNELS = 5
CNN2_CHANNEL_NAMES: tuple[str, ...] = (
    "article_count",
    "sentiment_weighted_count",
    "tfidf_sum",
    "max_abs_sentiment",
    "recency_weighted_count",
)
CNN2_EVENT_TYPES: tuple[str, ...] = (
    "earnings",
    "guidance",
    "m_and_a",
    "regulation",
    "protocol_upgrade",
    "management_change",
    "legal",
    "macro_fed",
    "analyst_rating",
    "bankruptcy_delisting",
    "other",
)
CNN2_8K_ITEM_CODES: tuple[str, ...] = (
    "1.01",
    "2.02",
    "2.05",
    "2.06",
    "3.02",
    "4.02",
    "5.02",
    "7.01",
    "8.01",
    "9.01",
)
NUM_CLASSES = 3


@dataclass(frozen=True)
class AssetMeta:
    """Asset metadata used to establish deterministic CNN #2 row ordering."""

    asset_id: int
    ticker: str
    asset_class: str  # "equity" | "crypto" | ...
    gics_sector: str | None = None


@dataclass(frozen=True)
class ArticleDigestRecord:
    """Single filtered article / LLM digest record aligned to a panel day index."""

    day_idx: int
    asset_ids: Sequence[int]
    keywords: Sequence[str]
    sentiment: float  # in [-1, 1]
    event_type: str = "other"
    item_codes: Sequence[str] = ()


_NON_TRADABLE_CLASSES = frozenset(
    {"index", "future", "futures", "fx", "macro", "rate", "commodity"}
)


def order_cnn2_assets(
    assets: Sequence[AssetMeta],
    include_crypto_rows: bool = True,
) -> list[AssetMeta]:
    """Order equity/ETF rows by ``(gics_sector or 'ZZZ', ticker)`` then append crypto rows.

    Excludes non-tradable market/macro classes (``index``, ``future``, ``fx``, etc.) from the
    equity block.
    """
    equities: list[AssetMeta] = []
    cryptos: list[AssetMeta] = []
    for asset in assets:
        cls = asset.asset_class.lower()
        if cls == "crypto":
            cryptos.append(asset)
        elif cls not in _NON_TRADABLE_CLASSES:
            equities.append(asset)

    equities.sort(key=lambda a: (a.gics_sector or "ZZZ", a.ticker))
    if not include_crypto_rows:
        return equities
    cryptos.sort(key=lambda a: a.ticker)
    return equities + cryptos


def order_cnn2_market_assets(
    assets: Sequence[AssetMeta],
    market: str,
) -> list[AssetMeta]:
    """Return market-specific ordered assets for separated equity/crypto CNN #2 models.

    - ``"equity"``: non-crypto tradable assets sorted by ``(gics_sector or 'ZZZ', ticker)``.
    - ``"crypto"``: crypto assets sorted by ``ticker``.
    """
    mkt = market.strip().lower()
    if mkt == "equity":
        equities = [
            a
            for a in assets
            if a.asset_class.lower() != "crypto"
            and a.asset_class.lower() not in _NON_TRADABLE_CLASSES
        ]
        equities.sort(key=lambda a: (a.gics_sector or "ZZZ", a.ticker))
        return equities
    if mkt == "crypto":
        cryptos = [a for a in assets if a.asset_class.lower() == "crypto"]
        cryptos.sort(key=lambda a: a.ticker)
        return cryptos
    raise ValueError(f"unsupported market {market!r}; expected 'equity' or 'crypto'")


def _clean_keywords(keywords: Sequence[str]) -> list[str]:
    return [k.strip() for k in keywords if k and k.strip()]


@dataclass(frozen=True)
class ClosedKeywordVocab:
    """Point-in-time closed keyword vocabulary fit strictly on train-fold digests."""

    terms: list[str]
    term_to_idx: dict[str, int]
    idf: np.ndarray  # (W,) float32

    def __len__(self) -> int:
        return len(self.terms)

    @classmethod
    def fit(
        cls,
        records: Sequence[ArticleDigestRecord | Sequence[str]],
        top_k: int,
        y: Sequence[int] | np.ndarray | None = None,
        *,
        min_df: int = 1,
    ) -> ClosedKeywordVocab:
        """Fit a closed top-K vocabulary and IDF strictly on train-fold records.

        Uses multi-class Pearson chiÂ² relevance against ``y`` when provided (and non-constant),
        falling back to document frequency otherwise.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if min_df < 1:
            raise ValueError(f"min_df must be >= 1, got {min_df}")

        n_docs = len(records)
        if n_docs == 0:
            return cls(terms=[], term_to_idx={}, idf=np.zeros(0, dtype=np.float32))

        doc_term_sets: list[set[str]] = []
        df_counts: Counter[str] = Counter()
        for rec in records:
            kws = rec.keywords if isinstance(rec, ArticleDigestRecord) else rec
            uniq = set(_clean_keywords(kws))
            doc_term_sets.append(uniq)
            df_counts.update(uniq)

        candidates = [t for t, df in df_counts.items() if df >= min_df]
        if not candidates:
            return cls(terms=[], term_to_idx={}, idf=np.zeros(0, dtype=np.float32))

        use_chi2 = False
        y_idx: np.ndarray | None = None
        n_classes = 0
        if y is not None:
            y_arr = np.asarray(y)
            if len(y_arr) != n_docs:
                raise ValueError(f"y length ({len(y_arr)}) must match records ({n_docs})")
            classes, y_idx = np.unique(y_arr, return_inverse=True)
            n_classes = len(classes)
            use_chi2 = n_classes >= 2

        if use_chi2 and y_idx is not None:
            cand_to_col = {t: i for i, t in enumerate(candidates)}
            o1 = np.zeros((len(candidates), n_classes), dtype=np.float64)
            for doc_i, uniq in enumerate(doc_term_sets):
                c = int(y_idx[doc_i])
                for t in uniq:
                    col = cand_to_col.get(t)
                    if col is not None:
                        o1[col, c] += 1.0

            n_c = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
            df_vec = o1.sum(axis=1)  # (V,)
            o0 = n_c[None, :] - o1

            p_c = n_c / float(n_docs)
            e1 = df_vec[:, None] * p_c[None, :]
            e0 = (float(n_docs) - df_vec)[:, None] * p_c[None, :]

            chi2_1 = np.where(e1 > 0.0, (o1 - e1) ** 2 / np.where(e1 > 0.0, e1, 1.0), 0.0)
            chi2_0 = np.where(e0 > 0.0, (o0 - e0) ** 2 / np.where(e0 > 0.0, e0, 1.0), 0.0)
            scores = (chi2_1 + chi2_0).sum(axis=1)

            order = sorted(
                range(len(candidates)),
                key=lambda i: (-float(scores[i]), -df_counts[candidates[i]], candidates[i]),
            )
            terms = [candidates[i] for i in order[:top_k]]
        else:
            candidates.sort(key=lambda t: (-df_counts[t], t))
            terms = candidates[:top_k]

        term_to_idx = {t: i for i, t in enumerate(terms)}
        idf = np.array(
            [math.log((n_docs + 1.0) / (df_counts[t] + 1.0)) + 1.0 for t in terms],
            dtype=np.float32,
        )
        return cls(terms=terms, term_to_idx=term_to_idx, idf=idf)

    def save(self, path: Path) -> None:
        """Atomically serialize the frozen vocabulary to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "terms": list(self.terms),
            "idf": [float(v) for v in self.idf],
        }
        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> ClosedKeywordVocab:
        """Load a frozen vocabulary from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        terms = [str(t) for t in data["terms"]]
        idf = np.asarray(data["idf"], dtype=np.float32)
        if len(terms) != len(idf):
            raise ValueError(f"vocab terms ({len(terms)}) != idf length ({len(idf)})")
        term_to_idx = {t: i for i, t in enumerate(terms)}
        return cls(terms=terms, term_to_idx=term_to_idx, idf=idf)


class Cnn2VoteDataset:
    """Streaming dataset producing 5-channel ``(5, H, W)`` rolling-window news grids."""

    def __init__(
        self,
        vocab: ClosedKeywordVocab,
        ordered_assets: Sequence[AssetMeta],
        records_by_day: dict[int, list[ArticleDigestRecord]],
        day_indices: Sequence[int] | np.ndarray,
        markets: Sequence[str],
        window_days: int = 5,
        decay_half_life: float = 2.0,
        log1p_count_channels: bool = False,
    ) -> None:
        if len(day_indices) != len(markets):
            raise ValueError(
                f"day_indices ({len(day_indices)}) and markets ({len(markets)}) must match"
            )
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")
        if decay_half_life <= 0.0:
            raise ValueError(f"decay_half_life must be > 0, got {decay_half_life}")

        self.vocab = vocab
        self.ordered_assets = list(ordered_assets)
        self.records_by_day = records_by_day
        self.day_indices = np.asarray(day_indices, dtype=np.int64)
        self.markets = list(markets)
        self.window_days = int(window_days)
        self.decay_half_life = float(decay_half_life)
        self.log1p_count_channels = bool(log1p_count_channels)
        self._asset_to_row = {a.asset_id: i for i, a in enumerate(self.ordered_assets)}
        self._day_sparse: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = self._preindex_days()

    def _preindex_days(
        self,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Pre-aggregate each day's records into compact sparse COO arrays once per fold."""
        n_rows = len(self.ordered_assets)
        n_cols = len(self.vocab.terms)
        if n_rows == 0 or n_cols == 0:
            return {}

        term_to_idx = self.vocab.term_to_idx
        idf = self.vocab.idf
        asset_to_row = self._asset_to_row
        out: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}

        for day_key, recs in self.records_by_day.items():
            if not recs:
                continue
            # Cell map: (row, col) -> [count, sent_sum, tfidf_sum, max_abs_sent]
            cells: dict[tuple[int, int], list[float]] = {}
            for rec in recs:
                # Strict PIT guard: only include records stamped for this day.
                if rec.day_idx != day_key:
                    continue
                rows = [asset_to_row[aid] for aid in set(rec.asset_ids) if aid in asset_to_row]
                if not rows:
                    continue
                cleaned = _clean_keywords(rec.keywords)
                doc_len = len(cleaned)
                if doc_len == 0:
                    continue
                kw_counts: dict[int, int] = {}
                for kw in cleaned:
                    col = term_to_idx.get(kw)
                    if col is not None:
                        kw_counts[col] = kw_counts.get(col, 0) + 1
                if not kw_counts:
                    continue

                sent = float(rec.sentiment)
                abs_sent = abs(sent)
                inv_len = 1.0 / float(doc_len)
                for col, cnt in kw_counts.items():
                    tfidf = (cnt * inv_len) * float(idf[col])
                    for row in rows:
                        key = (row, col)
                        acc = cells.get(key)
                        if acc is None:
                            cells[key] = [1.0, sent, tfidf, abs_sent]
                        else:
                            acc[0] += 1.0
                            acc[1] += sent
                            acc[2] += tfidf
                            if abs_sent > acc[3]:
                                acc[3] = abs_sent

            if not cells:
                continue
            m = len(cells)
            r_arr = np.empty(m, dtype=np.int32)
            c_arr = np.empty(m, dtype=np.int32)
            cnt_arr = np.empty(m, dtype=np.float32)
            sent_arr = np.empty(m, dtype=np.float32)
            tfidf_arr = np.empty(m, dtype=np.float32)
            maxabs_arr = np.empty(m, dtype=np.float32)
            for idx, ((r_i, c_i), vals) in enumerate(cells.items()):
                r_arr[idx] = r_i
                c_arr[idx] = c_i
                cnt_arr[idx] = vals[0]
                sent_arr[idx] = vals[1]
                tfidf_arr[idx] = vals[2]
                maxabs_arr[idx] = vals[3]
            out[int(day_key)] = (r_arr, c_arr, cnt_arr, sent_arr, tfidf_arr, maxabs_arr)
        return out

    def __len__(self) -> int:
        return int(len(self.day_indices))

    def _build_grid(self, day_idx: int) -> np.ndarray:
        n_rows = len(self.ordered_assets)
        n_cols = len(self.vocab.terms)
        grid = np.zeros((CNN2_NUM_CHANNELS, n_rows, n_cols), dtype=np.float32)
        if n_rows == 0 or n_cols == 0:
            return grid

        start_day = day_idx - self.window_days + 1
        half_life = self.decay_half_life

        for d in range(start_day, day_idx + 1):
            sp = self._day_sparse.get(d)
            if sp is None:
                continue
            r_arr, c_arr, cnt_arr, sent_arr, tfidf_arr, maxabs_arr = sp
            recency = np.float32(0.5 ** (float(day_idx - d) / half_life))
            grid[0, r_arr, c_arr] += cnt_arr
            grid[1, r_arr, c_arr] += sent_arr
            grid[2, r_arr, c_arr] += tfidf_arr
            grid[3, r_arr, c_arr] = np.maximum(grid[3, r_arr, c_arr], maxabs_arr)
            grid[4, r_arr, c_arr] += cnt_arr * recency

        if self.log1p_count_channels:
            for c in (0, 2, 4):
                grid[c] = np.log1p(np.maximum(grid[c], 0.0))

        return grid

    def get_batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = len(idx_arr)
        n_rows = len(self.ordered_assets)
        n_cols = len(self.vocab.terms)
        x = np.zeros((bsz, CNN2_NUM_CHANNELS, n_rows, n_cols), dtype=np.float32)
        flags = np.zeros((bsz,), dtype=np.float32)

        for b, i in enumerate(idx_arr):
            ii = int(i)
            x[b] = self._build_grid(int(self.day_indices[ii]))
            flags[b] = 1.0 if self.markets[ii].lower() == "crypto" else 0.0

        return {
            "x": torch.from_numpy(x),
            "market_flag": torch.from_numpy(flags),
        }


class Cnn2Temporal1dDataset:
    """Streaming 1D temporal dataset producing ``(B, F_total, W)`` news + market-context windows.

    Strictly PIT (per-day aggregation; weekend news rolls forward into next XNYS session for
    equities). At each day ``t``, builds:
      - ``3 * K`` keyword channels: ``[log1p(count), sentiment_sum, log1p(tfidf_sum)]``
      - ``4 * (N_sectors + 1)`` aggregate + per-sector news stats:
        ``[log1p(count), mean_sentiment, max_abs_sentiment, pos_share]``
      - Optional ``2 * Fm`` market context channels from ``panel.adj_market`` (values + finite mask)
    """

    def __init__(
        self,
        vocab: ClosedKeywordVocab,
        ordered_assets: Sequence[AssetMeta],
        records_by_day: dict[int, list[ArticleDigestRecord]],
        day_indices: Sequence[int] | np.ndarray,
        markets: Sequence[str],
        *,
        window_days: int = 16,
        panel: VotePanel | None = None,
        include_market_context: bool = False,
        market: str | None = None,
    ) -> None:
        if len(day_indices) != len(markets):
            raise ValueError(
                f"day_indices ({len(day_indices)}) and markets ({len(markets)}) must match"
            )
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")

        self.vocab = vocab
        self.ordered_assets = list(ordered_assets)
        self.day_indices = np.asarray(day_indices, dtype=np.int64)
        self.markets = list(markets)
        self.window_days = int(window_days)
        self._panel = panel
        self.include_market_context = bool(include_market_context and panel is not None)
        self._eq_sessions = (
            panel.equity_session_indices() if panel is not None else np.empty(0, dtype=np.int64)
        )

        n_days = (
            panel.n_days
            if panel is not None
            else (
                max(
                    [int(self.day_indices.max()) if len(self.day_indices) else 0]
                    + list(records_by_day.keys())
                )
                + 1
            )
        )
        self._n_days = max(1, int(n_days))

        # Deterministic sector buckets for equity assets (empty list for crypto -> only "ALL").
        sectors = sorted(
            {
                a.gics_sector
                for a in self.ordered_assets
                if a.asset_class.lower() != "crypto" and a.gics_sector
            }
        )
        self._sectors = sectors
        self._sector_to_idx = {s: i for i, s in enumerate(sectors)}
        self._asset_sector = {
            a.asset_id: self._sector_to_idx.get(a.gics_sector or "", -1)
            for a in self.ordered_assets
        }
        self._valid_assets = {a.asset_id for a in self.ordered_assets}

        roll_to_sessions: np.ndarray | None = None
        if (
            market == "equity"
            and panel is not None
            and len(self._eq_sessions) < panel.n_days
            and len(self._eq_sessions) > 0
        ):
            roll_to_sessions = self._eq_sessions

        self._daily_mat = self._build_daily_matrix(
            records_by_day,
            n_days=self._n_days,
            roll_to_sessions=roll_to_sessions,
        )

    @property
    def n_features(self) -> int:
        return int(self._daily_mat.shape[1])

    def _build_daily_matrix(
        self,
        records_by_day: dict[int, list[ArticleDigestRecord]],
        *,
        n_days: int,
        roll_to_sessions: np.ndarray | None,
    ) -> np.ndarray:
        n_kw = len(self.vocab.terms)
        n_sec = len(self._sectors)
        n_sec_slots = n_sec + 1  # index 0 = ALL, 1..n_sec = individual GICS sectors
        term_to_idx = self.vocab.term_to_idx
        idf = self.vocab.idf

        kw_cnt = np.zeros((n_days, n_kw), dtype=np.float32)
        kw_sent = np.zeros((n_days, n_kw), dtype=np.float32)
        kw_tfidf = np.zeros((n_days, n_kw), dtype=np.float32)

        sec_cnt = np.zeros((n_days, n_sec_slots), dtype=np.float32)
        sec_sent = np.zeros((n_days, n_sec_slots), dtype=np.float32)
        sec_maxabs = np.zeros((n_days, n_sec_slots), dtype=np.float32)
        sec_pos = np.zeros((n_days, n_sec_slots), dtype=np.float32)

        for day_key, recs in records_by_day.items():
            if not recs:
                continue
            target_day = int(day_key)
            if roll_to_sessions is not None:
                pos = int(np.searchsorted(roll_to_sessions, target_day, side="left"))
                if pos >= len(roll_to_sessions):
                    continue
                target_day = int(roll_to_sessions[pos])
            if target_day < 0 or target_day >= n_days:
                continue

            for rec in recs:
                if rec.day_idx != day_key:
                    continue
                matched_aids = [aid for aid in set(rec.asset_ids) if aid in self._valid_assets]
                if not matched_aids:
                    continue
                sent = float(rec.sentiment)
                abs_sent = abs(sent)
                is_pos = 1.0 if sent > 0.0 else 0.0

                # Update ALL bucket (slot 0) and any matched GICS sector buckets.
                sec_slots = {0}
                for aid in matched_aids:
                    si = self._asset_sector.get(aid, -1)
                    if si >= 0:
                        sec_slots.add(si + 1)
                for sl in sec_slots:
                    sec_cnt[target_day, sl] += 1.0
                    sec_sent[target_day, sl] += sent
                    if abs_sent > sec_maxabs[target_day, sl]:
                        sec_maxabs[target_day, sl] = abs_sent
                    sec_pos[target_day, sl] += is_pos

                cleaned = _clean_keywords(rec.keywords)
                doc_len = len(cleaned)
                if doc_len == 0 or n_kw == 0:
                    continue
                kw_counts: dict[int, int] = {}
                for kw in cleaned:
                    col = term_to_idx.get(kw)
                    if col is not None:
                        kw_counts[col] = kw_counts.get(col, 0) + 1
                if not kw_counts:
                    continue
                inv_len = 1.0 / float(doc_len)
                for col, cnt in kw_counts.items():
                    kw_cnt[target_day, col] += 1.0
                    kw_sent[target_day, col] += sent
                    kw_tfidf[target_day, col] += (cnt * inv_len) * float(idf[col])

        blocks: list[np.ndarray] = []
        if n_kw > 0:
            blocks.append(np.log1p(kw_cnt))
            blocks.append(kw_sent)
            blocks.append(np.log1p(np.maximum(kw_tfidf, 0.0)))

        sec_denom = np.maximum(sec_cnt, 1.0)
        sec_mean_sent = np.where(sec_cnt > 0.0, sec_sent / sec_denom, 0.0).astype(np.float32)
        sec_pos_share = np.where(sec_cnt > 0.0, sec_pos / sec_denom, 0.5).astype(np.float32)
        blocks.append(np.log1p(sec_cnt))
        blocks.append(sec_mean_sent)
        blocks.append(sec_maxabs)
        blocks.append(sec_pos_share)

        if (
            self.include_market_context
            and self._panel is not None
            and self._panel.n_market_features > 0
        ):
            mkt_arr = np.asarray(self._panel.adj_market[:n_days], dtype=np.float32)
            mkt_mask = np.isfinite(mkt_arr).astype(np.float32)
            blocks.append(mkt_arr)
            blocks.append(mkt_mask)

        return np.concatenate(blocks, axis=1).astype(np.float32, copy=False)

    def __len__(self) -> int:
        return int(len(self.day_indices))

    def _slice_window(self, day_idx: int, market: str) -> np.ndarray:
        w = self.window_days
        p = self._panel
        if (
            p is not None
            and market.lower() == "equity"
            and len(self._eq_sessions) < p.n_days
            and len(self._eq_sessions) > 0
        ):
            win = p.slice_window_sessions(self._daily_mat, day_idx, w, self._eq_sessions)
        elif p is not None:
            win = p.slice_window(self._daily_mat, day_idx, w)
        else:
            start = day_idx - w + 1
            win = np.full((w, self._daily_mat.shape[1]), np.nan, dtype=np.float32)
            src_lo = max(0, start)
            src_hi = min(self._n_days, day_idx + 1)
            if src_hi > src_lo:
                dst_lo = src_lo - start
                win[dst_lo : dst_lo + (src_hi - src_lo)] = self._daily_mat[src_lo:src_hi]
        return win.transpose(1, 0)  # (F, W)

    def get_batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = len(idx_arr)
        x = np.empty((bsz, self.n_features, self.window_days), dtype=np.float32)
        flags = np.zeros((bsz,), dtype=np.float32)
        for b, i in enumerate(idx_arr):
            ii = int(i)
            mkt = self.markets[ii]
            x[b] = self._slice_window(int(self.day_indices[ii]), mkt)
            flags[b] = 1.0 if mkt.lower() == "crypto" else 0.0
        return {
            "x": torch.from_numpy(x),
            "market_flag": torch.from_numpy(flags),
        }


def compute_pit_asset_weights(
    dollar_vol_panel: np.ndarray,
    market_mask: np.ndarray,
    *,
    lookback_days: int = 21,
    power: float = 0.75,
    clip_min: float = 0.1,
    clip_max: float = 15.0,
    megacap_top_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal PIT asset importance weights and mega-cap flags from ADV.

    Uses only bars in ``[max(0, t - lookback_days + 1), t]`` (zero lookahead). On each day ``t``,
    restricted to ``market_mask``:
        ``w(t, a) = clip(ADV(t, a)^power / mean_active(ADV(t, :)^power), clip_min, clip_max)``
    Assets with no positive dollar volume in the trailing window default to weight ``1.0`` and
    ``is_megacap = False``. Top ``megacap_top_frac`` (at least 1) of active assets on day ``t``
    are flagged ``is_megacap = True``.

    Returns:
        ``(weights, is_megacap)`` with shapes ``(T, A)`` (``float32``) and ``(T, A)`` (``bool``).
    """
    if lookback_days < 1:
        raise ValueError(f"lookback_days must be >= 1, got {lookback_days}")
    dv = np.asarray(dollar_vol_panel, dtype=np.float64)
    if dv.ndim != 2:
        raise ValueError(f"dollar_vol_panel must be 2D (T, A), got shape {dv.shape}")
    n_t, n_a = dv.shape
    mask = np.asarray(market_mask, dtype=bool)
    if mask.shape != (n_a,):
        raise ValueError(f"market_mask shape {mask.shape} != ({n_a},)")

    weights = np.ones((n_t, n_a), dtype=np.float32)
    is_megacap = np.zeros((n_t, n_a), dtype=bool)
    if n_t == 0 or n_a == 0 or not np.any(mask):
        return weights, is_megacap

    sub_dv = dv[:, mask]
    valid = np.isfinite(sub_dv) & (sub_dv > 0.0)
    safe_dv = np.where(valid, sub_dv, 0.0)
    valid_f = valid.astype(np.float64)

    # Strictly causal trailing window sums via prefix sums: window [t - L + 1, t].
    csum_dv = np.cumsum(safe_dv, axis=0)
    csum_cnt = np.cumsum(valid_f, axis=0)
    if lookback_days < n_t:
        win_dv = csum_dv.copy()
        win_cnt = csum_cnt.copy()
        win_dv[lookback_days:] -= csum_dv[:-lookback_days]
        win_cnt[lookback_days:] -= csum_cnt[:-lookback_days]
    else:
        win_dv = csum_dv
        win_cnt = csum_cnt

    adv = np.where(win_cnt > 0.0, win_dv / np.maximum(win_cnt, 1.0), 0.0)
    raw_w = np.where(adv > 0.0, np.power(np.maximum(adv, 0.0), float(power)), 0.0)
    active = raw_w > 0.0

    mkt_cols = np.flatnonzero(mask)
    for t in range(n_t):
        act_t = active[t]
        n_act = int(act_t.sum())
        if n_act == 0:
            continue
        rw_t = raw_w[t]
        mean_act = float(rw_t[act_t].mean())
        if mean_act > 0.0:
            w_t = np.ones(len(mkt_cols), dtype=np.float32)
            w_t[act_t] = np.clip(rw_t[act_t] / mean_act, clip_min, clip_max).astype(np.float32)
            weights[t, mkt_cols] = w_t
        adv_act = adv[t, act_t]
        k = max(1, int(math.ceil(n_act * float(megacap_top_frac))))
        thresh = float(np.partition(adv_act, n_act - k)[n_act - k])
        is_megacap[t, mkt_cols] = act_t & (adv[t] >= thresh)

    return weights, is_megacap


def _causal_rolling_zscore(
    x: np.ndarray,
    *,
    window: int = 20,
    min_periods: int = 3,
    clip: float = 5.0,
) -> np.ndarray:
    """Strictly causal rolling z-score along axis 0 over ``[max(0, t - window + 1), t]``."""
    arr = np.asarray(x, dtype=np.float64)
    n_t = arr.shape[0]
    if n_t == 0:
        return np.zeros_like(arr, dtype=np.float32)
    w = max(2, int(window))
    safe = np.where(np.isfinite(arr), arr, 0.0)
    cs1 = np.cumsum(safe, axis=0)
    cs2 = np.cumsum(safe * safe, axis=0)
    sum1 = cs1.copy()
    sum2 = cs2.copy()
    if w < n_t:
        sum1[w:] -= cs1[:-w]
        sum2[w:] -= cs2[:-w]
    counts = np.minimum(np.arange(1, n_t + 1, dtype=np.float64), float(w))
    c_shape = (n_t,) + (1,) * (arr.ndim - 1)
    cnt = counts.reshape(c_shape)
    mean = sum1 / cnt
    var = np.maximum(sum2 / cnt - mean * mean, 0.0)
    std = np.sqrt(var)
    valid = (cnt >= float(min_periods)) & (std > 1e-4)
    z = np.where(valid, (safe - mean) / np.where(valid, std, 1.0), 0.0)
    return np.clip(z, -float(clip), float(clip)).astype(np.float32)


def _extract_record_item_codes(rec: ArticleDigestRecord) -> list[str]:
    """Return canonical 8-K item codes from ``rec.item_codes`` or ``item_X_XX`` keywords."""
    if rec.item_codes:
        return [str(c).strip() for c in rec.item_codes if c]
    out: list[str] = []
    for kw in rec.keywords:
        if kw.startswith("item_") and len(kw) == 9 and kw[6] == "_":
            out.append(f"{kw[5]}.{kw[7:9]}")
    return out


class Cnn2StructuredEventDataset:
    """EXP-028 structured-event, ADV-weighted, and ``delta_mlp`` 1D temporal CNN #2 dataset.

    Produces ``(B, F_news, W)`` float32 sequences with zero chiÂ² bag-of-words overfitting:
      1. 11 canonical ``event_type`` classes x 3 (33 ch):
         ``log1p(w_cnt), w_sent_sum, w_event_share``
      2. 10 canonical SEC 8-K item buckets x 2 (20 ch equity only, 0 ch crypto):
         ``log1p(w_cnt), w_sent_sum``
      3. Sector + ``ALL`` intensity & causal 20d z-score (``5 * (N_sectors + 1)`` ch):
         ``log1p(w_cnt), w_mean_sent, max_abs_w_sent, w_pos_share, intensity_z20``
      4. Market-wide breadth & mega-cap pulse (6 ch):
         ``breadth_pct, weighted_breadth, sent_dispersion, net_pos_minus_neg,
         megacap_cnt, megacap_sent``
      5. ``delta_mlp`` dense news-shock & feature-delta summaries (9 ch):
         ``w_shock_mean, w_shock_max, w_catalyst_mean, news_avail_share,
         w_adj_asset_l2_mean, w_adj_asset_l2_max, w_adj_asset_signed_mean,
         adj_market_l2, adj_market_signed_mean``

    Total: 128 channels for equity (11 GICS sectors) / 53 channels for crypto (0 sectors).
    """

    def __init__(
        self,
        ordered_assets: Sequence[AssetMeta],
        records_by_day: dict[int, list[ArticleDigestRecord]],
        day_indices: Sequence[int] | np.ndarray,
        markets: Sequence[str],
        *,
        window_days: int = 16,
        panel: VotePanel | None = None,
        asset_weights: np.ndarray | None = None,
        is_megacap: np.ndarray | None = None,
        market: str | None = None,
        include_market_context: bool = False,
        intensity_z_window: int = 20,
        event_types: Sequence[str] = CNN2_EVENT_TYPES,
        item_codes: Sequence[str] = CNN2_8K_ITEM_CODES,
    ) -> None:
        if len(day_indices) != len(markets):
            raise ValueError(
                f"day_indices ({len(day_indices)}) and markets ({len(markets)}) must match"
            )
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")

        self.ordered_assets = list(ordered_assets)
        self.day_indices = np.asarray(day_indices, dtype=np.int64)
        self.markets = list(markets)
        self.window_days = int(window_days)
        self._panel = panel
        self.include_market_context = bool(include_market_context and panel is not None)
        self._intensity_z_window = int(intensity_z_window)
        self._event_types = tuple(event_types)
        self._event_to_idx = {e: i for i, e in enumerate(self._event_types)}
        self._default_event_idx = self._event_to_idx.get("other", len(self._event_types) - 1)

        inferred_mkt = (
            market.strip().lower()
            if market is not None
            else (self.markets[0].lower() if self.markets else "equity")
        )
        self._is_crypto = inferred_mkt == "crypto"
        self._item_codes = () if self._is_crypto else tuple(item_codes)
        self._item_to_idx = {c: i for i, c in enumerate(self._item_codes)}

        self._eq_sessions = (
            panel.equity_session_indices() if panel is not None else np.empty(0, dtype=np.int64)
        )
        n_days = (
            panel.n_days
            if panel is not None
            else (
                max(
                    [int(self.day_indices.max()) if len(self.day_indices) else 0]
                    + list(records_by_day.keys())
                )
                + 1
            )
        )
        self._n_days = max(1, int(n_days))

        sectors = sorted(
            {
                a.gics_sector
                for a in self.ordered_assets
                if a.asset_class.lower() != "crypto" and a.gics_sector
            }
        )
        self._sectors = sectors
        self._sector_to_idx = {s: i for i, s in enumerate(sectors)}
        self._asset_sector = {
            a.asset_id: self._sector_to_idx.get(a.gics_sector or "", -1)
            for a in self.ordered_assets
        }
        self._valid_assets = {a.asset_id for a in self.ordered_assets}

        # Map asset_id -> column index in panel / asset_weights.
        self._aid_to_panel_col: dict[int, int] = {}
        if panel is not None:
            for col_i, aid in enumerate(panel.asset_ids):
                self._aid_to_panel_col[int(aid)] = col_i
        else:
            for col_i, a in enumerate(self.ordered_assets):
                self._aid_to_panel_col[a.asset_id] = col_i

        roll_to_sessions: np.ndarray | None = None
        if (
            not self._is_crypto
            and panel is not None
            and len(self._eq_sessions) < panel.n_days
            and len(self._eq_sessions) > 0
        ):
            roll_to_sessions = self._eq_sessions

        self._daily_mat = self._build_daily_matrix(
            records_by_day,
            n_days=self._n_days,
            roll_to_sessions=roll_to_sessions,
            asset_weights=asset_weights,
            is_megacap=is_megacap,
        )

    @property
    def n_features(self) -> int:
        return int(self._daily_mat.shape[1])

    def _compute_delta_mlp_channels(
        self,
        n_days: int,
        asset_weights: np.ndarray | None,
    ) -> np.ndarray:
        """Compute 9 dense ``delta_mlp`` channels strictly per-day (zero lookahead)."""
        out = np.zeros((n_days, 9), dtype=np.float32)
        p = self._panel
        if p is None:
            return out

        cols = [
            self._aid_to_panel_col[a.asset_id]
            for a in self.ordered_assets
            if a.asset_id in self._aid_to_panel_col
        ]
        col_arr = np.asarray(cols, dtype=np.int64)
        n_c = len(col_arr)
        chunk_days = 256

        if n_c > 0:
            for s0 in range(0, n_days, chunk_days):
                s1 = min(n_days, s0 + chunk_days)
                w_sub = (
                    np.asarray(asset_weights[s0:s1][:, col_arr], dtype=np.float32)
                    if asset_weights is not None
                    else np.ones((s1 - s0, n_c), dtype=np.float32)
                )
                w_sub = np.where(np.isfinite(w_sub) & (w_sub > 0.0), w_sub, 1.0)

                # news_meta: [news_shock, news_catalyst, news_available]
                nm = np.asarray(p.news_meta[s0:s1], dtype=np.float32)[:, col_arr, :]
                shock = nm[:, :, 0]
                cat = nm[:, :, 1]
                avail = nm[:, :, 2]

                shock_ok = np.isfinite(shock)
                w_sh = np.where(shock_ok, w_sub, 0.0)
                w_sh_sum = np.maximum(w_sh.sum(axis=1), 1e-6)
                shock_safe = np.where(shock_ok, shock, 0.0)
                out[s0:s1, 0] = (shock_safe * w_sh).sum(axis=1) / w_sh_sum
                out[s0:s1, 1] = np.max(shock_safe * w_sh, axis=1)

                cat_ok = np.isfinite(cat)
                w_ct = np.where(cat_ok, w_sub, 0.0)
                w_ct_sum = np.maximum(w_ct.sum(axis=1), 1e-6)
                out[s0:s1, 2] = (np.where(cat_ok, cat, 0.0) * w_ct).sum(axis=1) / w_ct_sum

                avail_ok = np.isfinite(avail)
                avail_cnt = np.maximum(avail_ok.sum(axis=1), 1)
                out[s0:s1, 3] = np.where(avail_ok, avail, 0.0).sum(axis=1) / avail_cnt

                # adj_asset - raw_asset feature deltas
                if p.n_asset_features > 0:
                    raw_a = np.asarray(p.raw_asset[s0:s1], dtype=np.float32)[:, col_arr, :]
                    adj_a = np.asarray(p.adj_asset[s0:s1], dtype=np.float32)[:, col_arr, :]
                    diff_a = adj_a - raw_a
                    diff_ok = np.isfinite(diff_a)
                    diff_safe = np.where(diff_ok, diff_a, 0.0)
                    cnt_f = np.maximum(diff_ok.sum(axis=2), 1)
                    l2_a = np.sqrt((diff_safe * diff_safe).sum(axis=2) / cnt_f)
                    signed_a = diff_safe.sum(axis=2) / cnt_f
                    w_sum = np.maximum(w_sub.sum(axis=1), 1e-6)
                    out[s0:s1, 4] = (l2_a * w_sub).sum(axis=1) / w_sum
                    out[s0:s1, 5] = np.max(l2_a * w_sub, axis=1)
                    out[s0:s1, 6] = (signed_a * w_sub).sum(axis=1) / w_sum

        if p.n_market_features > 0:
            raw_m = np.asarray(p.raw_market[:n_days], dtype=np.float32)
            adj_m = np.asarray(p.adj_market[:n_days], dtype=np.float32)
            diff_m = adj_m - raw_m
            ok_m = np.isfinite(diff_m)
            safe_m = np.where(ok_m, diff_m, 0.0)
            cnt_m = np.maximum(ok_m.sum(axis=1), 1)
            out[:, 7] = np.sqrt((safe_m * safe_m).sum(axis=1) / cnt_m)
            out[:, 8] = safe_m.sum(axis=1) / cnt_m

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    def _build_daily_matrix(
        self,
        records_by_day: dict[int, list[ArticleDigestRecord]],
        *,
        n_days: int,
        roll_to_sessions: np.ndarray | None,
        asset_weights: np.ndarray | None,
        is_megacap: np.ndarray | None,
    ) -> np.ndarray:
        n_ev = len(self._event_types)
        n_items = len(self._item_codes)
        n_sec_slots = len(self._sectors) + 1  # 0 = ALL, 1..N_sectors = GICS sectors

        ev_wcnt = np.zeros((n_days, n_ev), dtype=np.float32)
        ev_wsent = np.zeros((n_days, n_ev), dtype=np.float32)

        item_wcnt = np.zeros((n_days, n_items), dtype=np.float32)
        item_wsent = np.zeros((n_days, n_items), dtype=np.float32)

        sec_wcnt = np.zeros((n_days, n_sec_slots), dtype=np.float32)
        sec_wsent = np.zeros((n_days, n_sec_slots), dtype=np.float32)
        sec_maxabs = np.zeros((n_days, n_sec_slots), dtype=np.float32)
        sec_wpos = np.zeros((n_days, n_sec_slots), dtype=np.float32)

        # Breadth & mega-cap accumulators per day.
        day_mentioned: dict[int, set[int]] = {}
        day_w_sum = np.zeros(n_days, dtype=np.float64)
        day_w_sent_sum = np.zeros(n_days, dtype=np.float64)
        day_w_sent2_sum = np.zeros(n_days, dtype=np.float64)
        day_art_cnt = np.zeros(n_days, dtype=np.int32)
        day_w_pos = np.zeros(n_days, dtype=np.float32)
        day_w_neg = np.zeros(n_days, dtype=np.float32)
        mega_wcnt = np.zeros(n_days, dtype=np.float32)
        mega_wsent = np.zeros(n_days, dtype=np.float32)

        w_shape = asset_weights.shape if asset_weights is not None else (0, 0)
        mc_shape = is_megacap.shape if is_megacap is not None else (0, 0)

        def _asset_w(day_i: int, aid: int) -> float:
            if asset_weights is None:
                return 1.0
            col = self._aid_to_panel_col.get(aid, -1)
            if 0 <= day_i < w_shape[0] and 0 <= col < w_shape[1]:
                val = float(asset_weights[day_i, col])
                return val if math.isfinite(val) and val > 0.0 else 1.0
            return 1.0

        def _asset_is_mega(day_i: int, aid: int) -> bool:
            if is_megacap is None:
                return False
            col = self._aid_to_panel_col.get(aid, -1)
            if 0 <= day_i < mc_shape[0] and 0 <= col < mc_shape[1]:
                return bool(is_megacap[day_i, col])
            return False

        for day_key, recs in records_by_day.items():
            if not recs:
                continue
            target_day = int(day_key)
            if roll_to_sessions is not None:
                pos = int(np.searchsorted(roll_to_sessions, target_day, side="left"))
                if pos >= len(roll_to_sessions):
                    continue
                target_day = int(roll_to_sessions[pos])
            if target_day < 0 or target_day >= n_days:
                continue

            for rec in recs:
                if rec.day_idx != day_key:
                    continue
                matched_aids = [aid for aid in set(rec.asset_ids) if aid in self._valid_assets]
                if not matched_aids:
                    continue
                # Strict PIT: use target_day (<= decision day) asset weight.
                w_art = max(_asset_w(target_day, aid) for aid in matched_aids)
                sent = float(rec.sentiment)
                w_sent = w_art * sent
                abs_w_sent = abs(w_sent)

                # 1. Event-type channels
                ev_idx = self._event_to_idx.get(rec.event_type.lower(), self._default_event_idx)
                ev_wcnt[target_day, ev_idx] += w_art
                ev_wsent[target_day, ev_idx] += w_sent

                # 2. SEC 8-K item channels (equity only)
                if n_items > 0:
                    for code in _extract_record_item_codes(rec):
                        ii = self._item_to_idx.get(code)
                        if ii is not None:
                            item_wcnt[target_day, ii] += w_art
                            item_wsent[target_day, ii] += w_sent

                # 3. Sector + ALL channels
                sec_slots = {0}
                for aid in matched_aids:
                    si = self._asset_sector.get(aid, -1)
                    if si >= 0:
                        sec_slots.add(si + 1)
                for sl in sec_slots:
                    sec_wcnt[target_day, sl] += w_art
                    sec_wsent[target_day, sl] += w_sent
                    if abs_w_sent > sec_maxabs[target_day, sl]:
                        sec_maxabs[target_day, sl] = abs_w_sent
                    if sent > 0.0:
                        sec_wpos[target_day, sl] += w_art

                # 4. Breadth & mega-cap pulse
                day_mentioned.setdefault(target_day, set()).update(matched_aids)
                day_art_cnt[target_day] += 1
                day_w_sum[target_day] += w_art
                day_w_sent_sum[target_day] += w_sent
                day_w_sent2_sum[target_day] += w_art * (sent * sent)
                if sent > 0.0:
                    day_w_pos[target_day] += w_art
                elif sent < 0.0:
                    day_w_neg[target_day] += w_art
                if any(_asset_is_mega(target_day, aid) for aid in matched_aids):
                    mega_wcnt[target_day] += w_art
                    mega_wsent[target_day] += w_sent

        blocks: list[np.ndarray] = []

        # Block 1: 11 event types x 3 (33 ch)
        ev_tot = ev_wcnt.sum(axis=1, keepdims=True)
        ev_share = np.where(ev_tot > 0.0, ev_wcnt / np.maximum(ev_tot, 1e-6), 0.0).astype(
            np.float32
        )
        blocks.append(np.log1p(ev_wcnt))
        blocks.append(ev_wsent)
        blocks.append(ev_share)

        # Block 2: 10 8-K item buckets x 2 (20 ch equity, 0 ch crypto)
        if n_items > 0:
            blocks.append(np.log1p(item_wcnt))
            blocks.append(item_wsent)

        # Block 3: Sector + ALL x 5 (60 ch equity, 5 ch crypto)
        log_sec_wcnt = np.log1p(sec_wcnt)
        sec_wmean_sent = np.where(
            sec_wcnt > 0.0, sec_wsent / np.maximum(sec_wcnt, 1e-6), 0.0
        ).astype(np.float32)
        sec_wpos_share = np.where(
            sec_wcnt > 0.0, sec_wpos / np.maximum(sec_wcnt, 1e-6), 0.5
        ).astype(np.float32)
        if roll_to_sessions is not None and len(roll_to_sessions) > 0:
            sec_z = np.zeros_like(log_sec_wcnt, dtype=np.float32)
            valid_sess = roll_to_sessions[(roll_to_sessions >= 0) & (roll_to_sessions < n_days)]
            if len(valid_sess) > 0:
                sec_z[valid_sess] = _causal_rolling_zscore(
                    log_sec_wcnt[valid_sess], window=self._intensity_z_window
                )
        else:
            sec_z = _causal_rolling_zscore(log_sec_wcnt, window=self._intensity_z_window)
        blocks.append(log_sec_wcnt)
        blocks.append(sec_wmean_sent)
        blocks.append(sec_maxabs)
        blocks.append(sec_wpos_share)
        blocks.append(sec_z)

        # Block 4: Market-wide breadth & mega-cap pulse (6 ch)
        n_assets_tot = max(len(self.ordered_assets), 1)
        breadth_pct = np.zeros(n_days, dtype=np.float32)
        weighted_breadth = np.zeros(n_days, dtype=np.float32)
        for d_i, aids in day_mentioned.items():
            breadth_pct[d_i] = float(len(aids)) / float(n_assets_tot)
            weighted_breadth[d_i] = math.log1p(sum(_asset_w(d_i, aid) for aid in aids))
        mean_s = np.where(day_w_sum > 0.0, day_w_sent_sum / np.maximum(day_w_sum, 1e-6), 0.0)
        var_s = np.where(
            day_art_cnt >= 2,
            np.maximum(day_w_sent2_sum / np.maximum(day_w_sum, 1e-6) - mean_s * mean_s, 0.0),
            0.0,
        )
        sent_disp = np.sqrt(var_s).astype(np.float32)
        net_pos_neg = np.where(
            day_w_sum > 0.0, (day_w_pos - day_w_neg) / np.maximum(day_w_sum, 1e-6), 0.0
        ).astype(np.float32)
        mega_log_cnt = np.log1p(mega_wcnt)
        mega_sent = np.where(
            mega_wcnt > 0.0, mega_wsent / np.maximum(mega_wcnt, 1e-6), 0.0
        ).astype(np.float32)
        blocks.append(
            np.stack(
                [breadth_pct, weighted_breadth, sent_disp, net_pos_neg, mega_log_cnt, mega_sent],
                axis=1,
            )
        )

        # Block 5: delta_mlp dense signals (9 ch)
        blocks.append(self._compute_delta_mlp_channels(n_days, asset_weights))

        if (
            self.include_market_context
            and self._panel is not None
            and self._panel.n_market_features > 0
        ):
            mkt_arr = np.asarray(self._panel.adj_market[:n_days], dtype=np.float32)
            mkt_mask = np.isfinite(mkt_arr).astype(np.float32)
            blocks.append(mkt_arr)
            blocks.append(mkt_mask)

        return np.concatenate(blocks, axis=1).astype(np.float32, copy=False)

    def __len__(self) -> int:
        return int(len(self.day_indices))

    def _slice_window(self, day_idx: int, market: str) -> np.ndarray:
        w = self.window_days
        p = self._panel
        if (
            p is not None
            and market.lower() == "equity"
            and len(self._eq_sessions) < p.n_days
            and len(self._eq_sessions) > 0
        ):
            win = p.slice_window_sessions(self._daily_mat, day_idx, w, self._eq_sessions)
        elif p is not None:
            win = p.slice_window(self._daily_mat, day_idx, w)
        else:
            start = day_idx - w + 1
            win = np.full((w, self._daily_mat.shape[1]), np.nan, dtype=np.float32)
            src_lo = max(0, start)
            src_hi = min(self._n_days, day_idx + 1)
            if src_hi > src_lo:
                dst_lo = src_lo - start
                win[dst_lo : dst_lo + (src_hi - src_lo)] = self._daily_mat[src_lo:src_hi]
        return win.transpose(1, 0)  # (F, W)

    def get_batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = len(idx_arr)
        x = np.empty((bsz, self.n_features, self.window_days), dtype=np.float32)
        flags = np.zeros((bsz,), dtype=np.float32)
        for b, i in enumerate(idx_arr):
            ii = int(i)
            mkt = self.markets[ii]
            x[b] = self._slice_window(int(self.day_indices[ii]), mkt)
            flags[b] = 1.0 if mkt.lower() == "crypto" else 0.0
        return {
            "x": torch.from_numpy(x),
            "market_flag": torch.from_numpy(flags),
        }


def fit_cnn2_scaler(
    dataset: StreamingDataset,
    fit_indices: np.ndarray,
    batch_size: int,
    scaler_mode: str = "pixel",
) -> StreamingScaler:
    """Fit a CNN #2 ``StreamingScaler`` strictly on ``fit_indices``.

    - ``"pixel"``: standard per-pixel mean/std via ``StreamingScaler.fit_batches``.
    - ``"per_channel_log1p"`` / ``"per_channel"``: zero-mean, non-zero-RMS scaling per channel
      with shape ``(C, 1, 1)`` for 4D sparse grids.
    - ``"per_row"``: NaN-safe per-feature mean/std across ``(batch, W)`` with shape ``(F, 1)``
      for 3D ``(B, F, W)`` temporal sequences.
    """
    if scaler_mode == "pixel":
        return StreamingScaler.fit_batches(dataset, fit_indices, batch_size)
    if scaler_mode == "per_row":
        if len(fit_indices) == 0:
            raise ValueError("fit_indices must be non-empty")
        count: np.ndarray | None = None
        mean: np.ndarray | None = None
        m2: np.ndarray | None = None
        for start in range(0, len(fit_indices), batch_size):
            idx = fit_indices[start : start + batch_size]
            arr = np.asarray(_default_extract(dataset.get_batch(idx)), dtype=np.float64)
            if arr.ndim != 3:
                raise ValueError(f"per_row expects 3D (B, F, W) tensor, got shape {arr.shape}")
            n_f = arr.shape[1]
            if count is None:
                count = np.zeros(n_f, dtype=np.float64)
                mean = np.zeros(n_f, dtype=np.float64)
                m2 = np.zeros(n_f, dtype=np.float64)
            assert mean is not None and m2 is not None
            valid = np.isfinite(arr)
            n_b = valid.sum(axis=(0, 2))
            has = n_b > 0
            if not np.any(has):
                continue
            safe = np.where(valid, arr, 0.0)
            mean_b = np.zeros(n_f, dtype=np.float64)
            mean_b[has] = safe.sum(axis=(0, 2))[has] / n_b[has]
            diff = np.where(valid, arr - mean_b[None, :, None], 0.0)
            m2_b = (diff * diff).sum(axis=(0, 2))
            n_tot = count + n_b
            delta = mean_b - mean
            upd = n_tot > 0
            mean_new = mean.copy()
            mean_new[upd] = mean[upd] + delta[upd] * (n_b[upd] / n_tot[upd])
            w_coef = np.where(upd, count * n_b / np.maximum(n_tot, 1.0), 0.0)
            m2_new = m2 + m2_b + (delta * delta) * w_coef
            count, mean, m2 = n_tot, mean_new, m2_new
        assert count is not None and mean is not None and m2 is not None
        var = np.where(count > 0, m2 / np.maximum(count, 1.0), 1.0)
        std = np.sqrt(np.maximum(var, 0.0))
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        return StreamingScaler(
            mean=mean.reshape(-1, 1).astype(np.float32),
            std=std.reshape(-1, 1).astype(np.float32),
        )
    if scaler_mode not in ("per_channel_log1p", "per_channel"):
        raise ValueError(f"unsupported scaler_mode: {scaler_mode!r}")
    if len(fit_indices) == 0:
        raise ValueError("fit_indices must be non-empty")

    sum_sq: np.ndarray | None = None
    nz_count: np.ndarray | None = None

    for start in range(0, len(fit_indices), batch_size):
        idx = fit_indices[start : start + batch_size]
        arr = np.asarray(_default_extract(dataset.get_batch(idx)), dtype=np.float64)
        if arr.ndim != 4:
            raise ValueError(f"expected 4D (B, C, H, W) tensor, got shape {arr.shape}")
        n_ch = arr.shape[1]
        if sum_sq is None:
            sum_sq = np.zeros(n_ch, dtype=np.float64)
            nz_count = np.zeros(n_ch, dtype=np.float64)
        assert nz_count is not None
        valid_nz = np.isfinite(arr) & (arr != 0.0)
        safe = np.where(valid_nz, arr, 0.0)
        sum_sq += (safe * safe).sum(axis=(0, 2, 3))
        nz_count += valid_nz.sum(axis=(0, 2, 3))

    assert sum_sq is not None and nz_count is not None
    rms = np.where(nz_count > 0.0, np.sqrt(sum_sq / np.maximum(nz_count, 1.0)), 1.0)
    rms = np.where(nz_count > 0.0, np.maximum(rms, 1e-4), 1.0)
    rms = np.where(np.isfinite(rms), rms, 1.0)
    n_ch = len(rms)
    return StreamingScaler(
        mean=np.zeros((n_ch, 1, 1), dtype=np.float32),
        std=rms.reshape(n_ch, 1, 1).astype(np.float32),
    )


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


class _SpatialLayerNorm(nn.Module):
    """Channel-wise LayerNorm over ``(B, C, H, W)`` tensors via zero-copy GroupNorm(1, C)."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class _ConvBlock(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel: int,
        pool: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=kernel, padding=kernel // 2)
        self.norm = _SpatialLayerNorm(c_out)
        self.act = _make_activation(activation)
        self.pool = int(pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm(self.conv(x)))
        if self.pool > 1:
            kh = self.pool if x.shape[-2] >= self.pool else 1
            kw = self.pool if x.shape[-1] >= self.pool else 1
            if kh > 1 or kw > 1:
                x = F.max_pool2d(x, kernel_size=(kh, kw), ceil_mode=True)
        return x


class VoteCnn2(nn.Module):
    """Phase 9b CNN #2 vote model: 2D Asset x Keyword CNN or 1D Temporal Residual News CNN."""

    def __init__(
        self,
        in_channels: int = CNN2_NUM_CHANNELS,
        cfg: VoteCnn2Cfg | None = None,
        dropout: float = 0.1,
        include_market_flag: bool = True,
        n_features: int | None = None,
    ) -> None:
        super().__init__()
        if cfg is None:
            raise ValueError("cfg (VoteCnn2Cfg) is required")
        self.cfg = cfg
        self.in_channels = int(in_channels)
        self.include_market_flag = bool(include_market_flag)
        self.temporal_1d = bool(getattr(cfg, "temporal_1d", False))
        self.n_features = None if n_features is None else int(n_features)

        if self.temporal_1d:
            if self.n_features is None or self.n_features < 1:
                raise ValueError(
                    f"n_features >= 1 is required when temporal_1d=True, got {n_features!r}"
                )
            c0 = int(cfg.channels[0])
            self.stem: nn.Module | None = nn.Sequential(
                nn.Conv1d(self.n_features, c0, kernel_size=1),
                nn.GroupNorm(1, c0),
                _make_activation(cfg.activation),
                nn.Dropout(dropout),
            )
            dilations = (1, 2, 1, 1)
            blocks: list[nn.Module] = []
            c_prev = c0
            for idx, c_out in enumerate(cfg.channels):
                dil = dilations[idx] if idx < len(dilations) else 1
                blocks.append(
                    _TemporalResBlock1d(
                        c_prev,
                        int(c_out),
                        kernel=cfg.kernel,
                        dilation=dil,
                        pool=cfg.pool,
                        activation=cfg.activation,
                        dropout=dropout * 0.5,
                    )
                )
                c_prev = int(c_out)
            self.blocks = nn.ModuleList(blocks)
            self.use_spp = False
            self.spp_levels: tuple[int, ...] = ()
            pooled_dim = c_prev * 2
        else:
            self.stem = None
            blocks = []
            c_prev = self.in_channels
            for c_out in cfg.channels:
                blocks.append(_ConvBlock(c_prev, int(c_out), cfg.kernel, cfg.pool, cfg.activation))
                c_prev = int(c_out)
            self.blocks = nn.ModuleList(blocks)

            self.use_spp = bool(cfg.use_spp)
            self.spp_levels = tuple(int(lvl) for lvl in cfg.spp_levels)
            if self.use_spp:
                pooled_dim = c_prev * sum(lvl * lvl for lvl in self.spp_levels)
            else:
                pooled_dim = c_prev * 2

        head_in_dim = pooled_dim + (1 if self.include_market_flag else 0)
        head_dim = int(cfg.channels[-1])
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, head_dim),
            _make_activation(cfg.activation),
            nn.Dropout(dropout),
            nn.Linear(head_dim, NUM_CLASSES),
        )
        self.aux_ret_head = nn.Linear(head_in_dim, 1)
        self._init_weights(cfg.init)

    def _init_weights(self, init_mode: str) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                if init_mode == "xavier_normal":
                    nn.init.xavier_normal_(m.weight)
                elif init_mode == "kaiming_normal":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                else:
                    raise ValueError(f"unsupported init mode: {init_mode!r}")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        market_flag: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.temporal_1d:
            if x.ndim != 3:
                raise ValueError(
                    f"VoteCnn2(temporal_1d=True) expects 3D (B, F, W), got {tuple(x.shape)}"
                )
            assert self.stem is not None
            h = self.stem(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0))
            for block in self.blocks:
                h = block(h)
            avg_p = F.adaptive_avg_pool1d(h, 1).flatten(1)
            max_p = F.adaptive_max_pool1d(h, 1).flatten(1)
            pooled = torch.cat([avg_p, max_p], dim=1)
        else:
            h = x
            for block in self.blocks:
                h = block(h)

            if self.use_spp:
                parts = [
                    F.adaptive_max_pool2d(h, output_size=(lvl, lvl)).flatten(1)
                    for lvl in self.spp_levels
                ]
                pooled = torch.cat(parts, dim=1)
            else:
                avg_p = F.adaptive_avg_pool2d(h, output_size=(1, 1)).flatten(1)
                max_p = F.adaptive_max_pool2d(h, output_size=(1, 1)).flatten(1)
                pooled = torch.cat([avg_p, max_p], dim=1)

        if self.include_market_flag:
            if market_flag is None:
                raise ValueError("market_flag is required when include_market_flag=True")
            flag = market_flag.reshape(pooled.shape[0], 1).to(
                dtype=pooled.dtype, device=pooled.device
            )
            trunk_feat = torch.cat([pooled, flag], dim=1)
        else:
            trunk_feat = pooled
        logits = self.head(trunk_feat)
        if return_aux:
            aux_pred = self.aux_ret_head(trunk_feat).squeeze(-1)
            return logits, aux_pred
        if self.training and torch.is_grad_enabled():
            logits = logits + 0.0 * self.aux_ret_head(trunk_feat).sum()
        return logits


def _build_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup ``0.05 -> 1.0`` followed by cosine decay ``1.0 -> 0.05``."""
    total = max(1, int(total_steps))
    warmup_steps = max(1, int(total * float(warmup_frac)))
    decay_steps = max(1, total - warmup_steps)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return 0.05 + 0.95 * (float(step_idx) / float(warmup_steps))
        progress = min(1.0, float(step_idx - warmup_steps) / float(decay_steps))
        return 0.05 + 0.475 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def train_cnn2_one(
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
    class_weight_mode: str = "sqrt_balanced",
    focal_gamma: float = 1.5,
    directional_loss_weight: float = 0.25,
    y_cont: np.ndarray | None = None,
    aux_ret_loss_weight: float | None = None,
    aux_huber_beta: float = 1.0,
    resources_cfg: ResourcesCfg | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FittedStreaming:
    """Train one CNN #2 seed with fit-only class weights, focal loss, and directional BCE."""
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

    model = build_model().to(dev)
    resolved_scaler_mode = (
        scaler_mode
        if scaler_mode is not None
        else str(getattr(getattr(model, "cfg", None), "scaler_mode", "pixel"))
    )
    resolved_warmup_frac = (
        float(warmup_frac)
        if warmup_frac is not None
        else float(getattr(getattr(model, "cfg", None), "warmup_frac", 0.0))
    )

    if use_scaler and scaler is None:
        scaler = fit_cnn2_scaler(dataset, inner.fit, bs, scaler_mode=resolved_scaler_mode)
    elif not use_scaler:
        scaler = None

    cw_np = _compute_class_weights(y_arr[inner.fit], class_weight_mode)
    cw_tensor: torch.Tensor | None = (
        torch.as_tensor(cw_np, dtype=torch.float32, device=dev) if cw_np is not None else None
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
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None
    if resolved_warmup_frac > 0.0:
        n_batches_per_epoch = max(1, math.ceil(len(inner.fit) / bs))
        steps_per_epoch = max(1, math.ceil(n_batches_per_epoch / ms.accum_steps))
        total_steps = max(1, steps_per_epoch * ms.max_epochs)
        scheduler = _build_warmup_cosine_scheduler(opt, total_steps, resolved_warmup_frac)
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
    del opt, fwd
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


def train_cnn2_seeds(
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
    class_weight_mode: str = "sqrt_balanced",
    focal_gamma: float = 1.5,
    directional_loss_weight: float = 0.25,
    y_cont: np.ndarray | None = None,
    aux_ret_loss_weight: float | None = None,
    aux_huber_beta: float = 1.0,
    resources_cfg: ResourcesCfg | None = None,
) -> list[FittedStreaming]:
    """Train ``ms.seeds`` independent CNN #2 seeds with balanced/focal/directional loss."""
    bs = batch_size or ms.batch_size
    scaler_bs = max(bs, 8)
    if use_scaler:
        if scaler_mode is not None:
            resolved_scaler_mode = scaler_mode
        else:
            probe = build_model()
            resolved_scaler_mode = str(
                getattr(getattr(probe, "cfg", None), "scaler_mode", "pixel")
            )
            del probe
        shared_scaler: StreamingScaler | None = fit_cnn2_scaler(
            dataset, inner.fit, scaler_bs, scaler_mode=resolved_scaler_mode
        )
    else:
        shared_scaler = None
    return [
        train_cnn2_one(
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
            focal_gamma=focal_gamma,
            directional_loss_weight=directional_loss_weight,
            y_cont=y_cont,
            aux_ret_loss_weight=aux_ret_loss_weight,
            aux_huber_beta=aux_huber_beta,
            resources_cfg=resources_cfg,
        )
        for k in range(ms.seeds)
    ]
