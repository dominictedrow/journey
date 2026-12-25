"""Digest encoding, pre-holdout digest loading, and PIT delta targets for ``delta_mlp``."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch
from torch.utils.data import Dataset

from qt.common.calendar import ET
from qt.common.config import Settings
from qt.models.llm.data import compute_delta_targets
from qt.models.llm.infer import (
    IMMUTABLE_DELTA_FEATURE_PREFIXES,
    is_mutable_delta_feature,
    mutable_delta_feature_mask,
    standardize_panel,
)
from qt.models.votes.data import VotePanel


@dataclass(frozen=True)
class DigestRow:
    """One ``article_digest`` record mapped to a ``VotePanel`` day index."""

    article_id: int
    released_at: datetime
    day_idx: int
    tickers: tuple[str, ...]
    keywords: tuple[str, ...]
    sentiment: float
    event_type: str


def digest_vector_dim(events: Sequence[str], keyword_hash_dim: int) -> int:
    """Fixed output width of :func:`encode_digest_record`."""
    return 1 + len(events) + int(keyword_hash_dim)


def encode_digest_record(
    sentiment: float,
    event_type: str,
    keywords: Sequence[str],
    events: Sequence[str],
    keyword_hash_dim: int,
) -> np.ndarray:
    """Encode an article digest into a fixed-width float32 vector.

    Layout: ``[sentiment (1), event_one_hot (len(events)), hashed_keywords_l2 (keyword_hash_dim)]``
    using deterministic ``hashlib.blake2b`` feature hashing for keywords.
    """
    n_ev = len(events)
    kh_dim = int(keyword_hash_dim)
    out = np.zeros((1 + n_ev + kh_dim,), dtype=np.float32)

    sent_val = float(sentiment) if np.isfinite(sentiment) else 0.0
    out[0] = np.float32(np.clip(sent_val, -1.0, 1.0))

    ev_map = {str(e): i for i, e in enumerate(events)}
    ev_idx = ev_map.get(str(event_type))
    if ev_idx is None:
        ev_idx = ev_map.get("other")
    if ev_idx is not None:
        out[1 + ev_idx] = 1.0

    if kh_dim > 0 and keywords:
        kw_vec = np.zeros((kh_dim,), dtype=np.float64)
        for raw_kw in keywords:
            kw = str(raw_kw).strip().lower()
            if not kw:
                continue
            digest = hashlib.blake2b(kw.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            bucket = h % kh_dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            kw_vec[bucket] += sign
        norm = float(np.linalg.norm(kw_vec))
        if norm > 0.0:
            out[1 + n_ev :] = (kw_vec / norm).astype(np.float32)

    return out


def panel_day_for_released(panel: VotePanel, released_at: datetime) -> int:
    """Map an article's ``released_at`` to the first panel day ``>= released_at`` (strict PIT).

    Returns ``-1`` if the panel is empty or ``released_at`` is strictly after the last panel date.
    """
    if panel.n_days == 0:
        return -1
    ts = pd.Timestamp(released_at)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    target = np.datetime64(ts.tz_localize(None), "ns")
    idx = int(np.searchsorted(panel.dates, target, side="left"))
    if idx >= panel.n_days:
        return -1
    return idx


def holdout_cutoff_et(settings: Settings) -> datetime:
    """Strict pre-holdout exclusive cutoff ``holdout.start 00:00 ET``."""
    hs = settings.config.validation.holdout.start
    return datetime(hs.year, hs.month, hs.day, tzinfo=ET)


def load_preholdout_digests_by_day(
    conn: psycopg.Connection,
    settings: Settings,
    llm_model: str | None,
    llm_version: int | None,
    panel: VotePanel,
) -> dict[int, list[DigestRow]]:
    """Load ``article_digest`` joined with ``articles`` strictly ``< holdout.start`` (ET).

    Maps each digest to its ``VotePanel`` day index (also enforcing that the mapped panel
    decision timestamp is strictly before ``holdout.start`` ET).
    """
    cutoff = holdout_cutoff_et(settings)
    cutoff_ns = np.datetime64(pd.Timestamp(cutoff).tz_convert("UTC").tz_localize(None), "ns")

    clauses = ["a.released_at < %s"]
    params: list[Any] = [cutoff]
    if llm_model is not None and llm_version is not None:
        clauses.append("d.model = %s AND d.version = %s")
        params.extend([str(llm_model), int(llm_version)])

    sql = (
        "SELECT d.article_id, a.released_at, d.tickers, d.keywords, d.sentiment, d.event_type "
        "FROM article_digest d JOIN articles a USING (article_id) "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY a.released_at ASC, d.article_id ASC"
    )
    rows = conn.execute(sql, tuple(params)).fetchall()

    by_day: dict[int, list[DigestRow]] = defaultdict(list)
    for article_id, released_at, tickers, keywords, sentiment, event_type in rows:
        di = panel_day_for_released(panel, released_at)
        if di < 0 or panel.dates[di] >= cutoff_ns:
            continue
        by_day[di].append(
            DigestRow(
                article_id=int(article_id),
                released_at=released_at,
                day_idx=di,
                tickers=tuple(str(t) for t in (tickers or ())),
                keywords=tuple(str(k).strip() for k in (keywords or ()) if k and str(k).strip()),
                sentiment=float(sentiment) if sentiment is not None else 0.0,
                event_type=str(event_type or "other"),
            )
        )
    return dict(by_day)


def fit_panel_feature_stats(
    panel: VotePanel,
    train_day_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-feature ``(asset_mean, asset_std, market_mean, market_std)`` on training days.

    Uses two-pass streaming over ``train_day_indices`` (O(1) RAM, strict no-lookahead).
    Constant or all-NaN features receive ``std = NaN`` so they are cleanly masked out of the
    Huber delta loss while inputs center safely with ``std = 1.0``.
    """
    n_fa = panel.n_asset_features
    n_fm = panel.n_market_features
    days = sorted({int(d) for d in train_day_indices})

    def _stats_for(arr: np.ndarray, n_feat: int) -> tuple[np.ndarray, np.ndarray]:
        if n_feat == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        cnt = np.zeros((n_feat,), dtype=np.int64)
        s1 = np.zeros((n_feat,), dtype=np.float64)
        for d in days:
            flat = np.asarray(arr[d], dtype=np.float64).reshape(-1, n_feat)
            fin = np.isfinite(flat)
            cnt += fin.sum(axis=0)
            s1 += np.where(fin, flat, 0.0).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(cnt > 0, s1 / cnt, 0.0)

        sq = np.zeros((n_feat,), dtype=np.float64)
        for d in days:
            flat = np.asarray(arr[d], dtype=np.float64).reshape(-1, n_feat)
            fin = np.isfinite(flat)
            diff = np.where(fin, flat - mean, 0.0)
            sq += (diff * diff).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            var = np.where(cnt > 1, np.maximum(0.0, sq / cnt), np.nan)
            std = np.sqrt(var)
        std = np.where(np.isfinite(std) & (std > 1e-12), std, np.nan)
        return mean.astype(np.float32), std.astype(np.float32)

    a_mean, a_std = _stats_for(panel.raw_asset, n_fa)
    m_mean, m_std = _stats_for(panel.raw_market, n_fm)
    return a_mean, a_std, m_mean, m_std


def compute_day_delta_targets(
    panel: VotePanel,
    day_idx: int,
    asset_std: np.ndarray,
    market_std: np.ndarray,
    *,
    delta_clip: float = 1.0,
    asset_mutable_mask: np.ndarray | None = None,
    market_mutable_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PIT next-session standardized delta targets for ``day_idx -> day_idx + 1``.

    Static/structural/fundamental features are masked to ``NaN`` so Huber loss ignores them
    while preserving unchanged ``(A, F_a)`` and ``(F_m,)`` tensor shapes.
    """
    if day_idx < 0 or day_idx + 1 >= panel.n_days:
        raise IndexError(f"day_idx {day_idx} has no next session in panel of length {panel.n_days}")
    a_t = np.asarray(panel.raw_asset[day_idx], dtype=np.float32)
    a_next = np.asarray(panel.raw_asset[day_idx + 1], dtype=np.float32)
    m_t = np.asarray(panel.raw_market[day_idx], dtype=np.float32)
    m_next = np.asarray(panel.raw_market[day_idx + 1], dtype=np.float32)
    target_a = compute_delta_targets(a_t, a_next, asset_std, clip=delta_clip)
    target_m = compute_delta_targets(m_t, m_next, market_std, clip=delta_clip)

    if asset_mutable_mask is None:
        af = getattr(panel, "asset_features", None)
        if af is not None and len(af) == target_a.shape[-1]:
            asset_mutable_mask = mutable_delta_feature_mask(af)
    if asset_mutable_mask is not None and not np.all(asset_mutable_mask):
        target_a = target_a.copy()
        target_a[:, ~asset_mutable_mask] = np.nan

    if market_mutable_mask is None:
        mf = getattr(panel, "market_features", None)
        if mf is not None and len(mf) == target_m.shape[-1]:
            market_mutable_mask = mutable_delta_feature_mask(mf)
    if market_mutable_mask is not None and not np.all(market_mutable_mask):
        target_m = target_m.copy()
        target_m[~market_mutable_mask] = np.nan

    return target_a, target_m


def mentioned_mask_for_tickers(
    article_tickers: Sequence[str],
    asset_tickers: Sequence[str],
) -> np.ndarray:
    """Boolean ``(A,)`` mask where asset ticker (or crypto base symbol) appears in article."""
    tset = {str(t).strip().upper() for t in (article_tickers or ()) if str(t).strip()}
    out = np.zeros((len(asset_tickers),), dtype=bool)
    if not tset:
        return out
    for i, t in enumerate(asset_tickers):
        tu = str(t).strip().upper()
        if tu in tset or tu.removesuffix("/USD") in tset:
            out[i] = True
    return out


class DeltaMlpDataset(Dataset):
    """Memory-lean PyTorch dataset of ``(day_idx, DigestRow)`` -> next-session Δ targets."""

    def __init__(
        self,
        samples: Sequence[DigestRow],
        panel: VotePanel,
        asset_tickers: Sequence[str],
        events: Sequence[str],
        keyword_hash_dim: int,
        asset_mean: np.ndarray,
        asset_std: np.ndarray,
        market_mean: np.ndarray,
        market_std: np.ndarray,
        *,
        delta_clip: float = 1.0,
    ) -> None:
        self._samples = list(samples)
        self._panel = panel
        self._asset_tickers = list(asset_tickers)
        self._events = list(events)
        self._keyword_hash_dim = int(keyword_hash_dim)
        self._asset_mean = asset_mean
        self._asset_std = asset_std
        self._market_mean = market_mean
        self._market_std = market_std
        self._delta_clip = float(delta_clip)
        af = getattr(panel, "asset_features", None)
        mf = getattr(panel, "market_features", None)
        self._asset_mutable = (
            mutable_delta_feature_mask(af)
            if af is not None and len(af) == panel.n_asset_features
            else None
        )
        self._market_mutable = (
            mutable_delta_feature_mask(mf)
            if mf is not None and len(mf) == panel.n_market_features
            else None
        )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self._samples[idx]
        d = rec.day_idx
        raw_a = np.asarray(self._panel.raw_asset[d], dtype=np.float32)
        raw_m = np.asarray(self._panel.raw_market[d], dtype=np.float32)
        in_a = standardize_panel(raw_a, self._asset_mean, self._asset_std)
        in_m = standardize_panel(raw_m, self._market_mean, self._market_std)
        target_a, target_m = compute_day_delta_targets(
            self._panel,
            d,
            self._asset_std,
            self._market_std,
            delta_clip=self._delta_clip,
            asset_mutable_mask=self._asset_mutable,
            market_mutable_mask=self._market_mutable,
        )
        ment = mentioned_mask_for_tickers(rec.tickers, self._asset_tickers)
        dig = encode_digest_record(
            rec.sentiment,
            rec.event_type,
            rec.keywords,
            self._events,
            self._keyword_hash_dim,
        )
        return (
            torch.from_numpy(in_a),
            torch.from_numpy(in_m),
            torch.from_numpy(ment),
            torch.from_numpy(dig),
            torch.from_numpy(target_a),
            torch.from_numpy(target_m),
        )


__all__ = [
    "IMMUTABLE_DELTA_FEATURE_PREFIXES",
    "DeltaMlpDataset",
    "DigestRow",
    "compute_day_delta_targets",
    "digest_vector_dim",
    "encode_digest_record",
    "fit_panel_feature_stats",
    "holdout_cutoff_et",
    "is_mutable_delta_feature",
    "load_preholdout_digests_by_day",
    "mentioned_mask_for_tickers",
    "mutable_delta_feature_mask",
    "panel_day_for_released",
]
