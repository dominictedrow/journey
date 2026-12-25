"""Unified Phase 9 vote job CLI, walk-forward OOF trainer, and live runner wiring (D-083, D-085).

Supports all 5 vote slots:
  - ``mlp``         (``vote_mlp``)         — 5d numeric MLP
  - ``cnn1``        (``vote_cnn1``)        — 64d 2D numeric CNN
  - ``polymarket``  (``vote_polymarket``)  — 5d Polymarket macro-bucket + numeric MLP
  - ``transformer`` (``vote_transformer``) — 64d numeric + variable-length digest word Transformer
  - ``cnn2``        (``vote_cnn2``)        — 5d Asset x closed-vocab keyword 2D CNN

Usage:
    python -m qt.models.votes.job --slot mlp --build-panel --fit
    python -m qt.models.votes.job --slot cnn2 --fit --allow-short-history
    python -m qt.models.votes.job --slot mlp --score --version 1 --run-id live_1 \
        --asof 2026-01-15T23:30:00Z
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch
from torch import nn

from qt.common.config import (
    Settings,
    VoteCnn1Cfg,
    VoteCnn2Cfg,
    VoteMlpCfg,
    VotePolymarketCfg,
    VoteTransformerCfg,
)
from qt.common.paths import REPO_ROOT
from qt.features.polymarket import compute_polymarket_features
from qt.models import registry
from qt.models.slots import MARKETS
from qt.models.train.device import detect
from qt.models.train.parallel import FoldWorkQueue, parse_gpu_list, run_worker_processes
from qt.models.train.resources import check_start
from qt.models.train.split import Inner, inner_split
from qt.models.train.streaming import (
    FittedStreaming,
    StreamingDataset,
    StreamingScaler,
    predict_streaming_ensemble,
    train_streaming_seeds,
)
from qt.models.votes import VoteRunner, register_vote_runner
from qt.models.votes.cnn1 import (
    Cnn1VoteDataset,
    VoteCnn1,
    active_market_row_indices,
    build_market_cross_section_tables,
    compute_correlation_row_order,
    train_cnn1_seeds,
)
from qt.models.votes.cnn2 import (
    CNN2_NUM_CHANNELS,
    ArticleDigestRecord,
    AssetMeta,
    ClosedKeywordVocab,
    Cnn2StructuredEventDataset,
    Cnn2Temporal1dDataset,
    Cnn2VoteDataset,
    VoteCnn2,
    compute_pit_asset_weights,
    order_cnn2_assets,
    order_cnn2_market_assets,
    train_cnn2_seeds,
)
from qt.models.votes.data import (
    VotePanel,
    VoteTargets,
    build_live_vote_panel_from_db,
    build_mlp_cross_section_tables,
    build_vote_panel_from_db,
    load_market_cash_targets,
    open_vote_panel,
    panel_is_fresh_for,
)
from qt.models.votes.eval import evaluate_oof_votes, write_live_votes, write_oof_votes
from qt.models.votes.mlp import MlpVoteDataset, VoteMlp
from qt.models.votes.news_keywords import extract_8k_item_codes, extract_article_keywords
from qt.models.votes.polymarket import (
    DAYS_PER_MONTH,
    PolymarketVoteDataset,
    VotePolymarket,
    check_polymarket_history_months,
)
from qt.models.votes.transformer import (
    DigestWordTokens,
    TransformerVoteDataset,
    VoteTransformer,
    precompute_daily_asset_means,
    train_transformer_seeds,
)
from qt.validation.holdout import in_holdout
from qt.validation.splits import build_oof, walk_forward

log = logging.getLogger(__name__)

SUPPORTED_SLOTS: tuple[str, ...] = ("mlp", "cnn1", "polymarket", "transformer", "cnn2")
SLOT_MODEL_NAMES: dict[str, str] = {
    "mlp": "vote_mlp",
    "cnn1": "vote_cnn1",
    "polymarket": "vote_polymarket",
    "transformer": "vote_transformer",
    "cnn2": "vote_cnn2",
}


def model_name_for_slot(slot: str) -> str:
    """Return canonical ``model_registry`` name for a vote slot."""
    if slot not in SLOT_MODEL_NAMES:
        raise ValueError(f"unsupported vote slot {slot!r}; expected one of {SUPPORTED_SLOTS}")
    return SLOT_MODEL_NAMES[slot]


def resolve_panel_dir(settings: Settings, panel_dir: Path | None = None) -> Path:
    """Resolve the shared vote feature panel directory."""
    if panel_dir is not None:
        return Path(panel_dir)
    p = Path(settings.config.models.votes.panel_dir)
    return p if p.is_absolute() else (REPO_ROOT / p)


# ---------------------------------------------------------------- history guards
def check_news_history_months(
    dates: Sequence[Any] | np.ndarray,
    min_months: float = 6.0,
) -> tuple[bool, float]:
    """Check whether distinct ``article_digest`` dates span at least ``min_months``.

    Returns ``(meets_gate, span_months)`` using ``(max_date - min_date).days / 30.4375``.
    Returns ``(False, 0.0)`` when fewer than 2 distinct dates are present.
    """
    date_list = list(dates)
    if len(date_list) < 2:
        return False, 0.0
    ts = pd.DatetimeIndex(pd.to_datetime(date_list, utc=True)).normalize().unique()
    if len(ts) < 2:
        return False, 0.0
    span_days = int((ts.max() - ts.min()).days)
    span_months = float(span_days) / DAYS_PER_MONTH
    return span_months >= float(min_months), span_months


# ---------------------------------------------------------------- DB auxiliary loaders
@dataclass(frozen=True)
class _RawDigestRow:
    released_at: datetime
    day_idx: int
    tickers: tuple[str, ...]
    keywords: tuple[str, ...]
    sentiment: float
    event_type: str
    item_codes: tuple[str, ...] = ()


def _panel_day_for_released(panel: VotePanel, released_at: datetime) -> int:
    """Map an article's ``released_at`` to the first panel day ``>= released_at`` (strict PIT).

    Returns ``-1`` if ``released_at`` is strictly after the panel's last date.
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


def _resolve_llm_model_version(conn: psycopg.Connection) -> tuple[str, int] | None:
    """Resolve the active LLM ``(model, version)`` for ``article_digest`` filtering.

    Uses ``registry.active(conn, 'llm')`` when non-stub; otherwise falls back to the latest
    ``(model, version)`` present in ``article_digest`` (or ``None`` if the table is empty).
    """
    active_llm = registry.active(conn, "llm")
    if active_llm is not None and not active_llm[0].startswith("stub_"):
        return active_llm
    row = conn.execute(
        "SELECT model, version FROM article_digest ORDER BY scored_at DESC, version DESC LIMIT 1"
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return (str(row[0]), int(row[1]))


def _load_raw_digests(
    conn: psycopg.Connection,
    panel: VotePanel,
    *,
    llm_model: str | None = None,
    llm_version: int | None = None,
    min_asof: datetime | None = None,
    max_asof: datetime | None = None,
    max_asof_exclusive: datetime | None = None,
    use_article_text_keywords: bool = False,
    extract_8k_items: bool = False,
) -> list[_RawDigestRow]:
    """Load PIT ``article_digest`` rows joined to ``articles.released_at``.

    When ``use_article_text_keywords=True`` or ``extract_8k_items=True``, merges ground-truth
    ``articles.tickers`` with ``article_digest.tickers`` and extracts canonical SEC 8-K item codes
    from ``articles.title`` / ``articles.body`` (plus cleaned keywords when
    ``use_article_text_keywords=True``).
    """
    clauses: list[str] = []
    params: list[Any] = []
    if llm_model is not None and llm_version is not None:
        clauses.append("d.model = %s AND d.version = %s")
        params.extend([llm_model, int(llm_version)])
    if min_asof is not None:
        clauses.append("a.released_at >= %s")
        params.append(min_asof)
    if max_asof is not None:
        clauses.append("a.released_at <= %s")
        params.append(max_asof)
    if max_asof_exclusive is not None:
        clauses.append("a.released_at < %s")
        params.append(max_asof_exclusive)

    where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    if use_article_text_keywords or extract_8k_items:
        # Disable parallel gather to avoid Docker /dev/shm exhaustion when dual-GPU workers
        # load 100k+ article bodies concurrently; sort the compact extracted rows in Python.
        conn.execute("SET max_parallel_workers_per_gather = 0")
        sql = (
            "SELECT a.released_at, d.article_id, d.tickers, a.tickers, d.keywords, d.sentiment, "
            "d.event_type, a.source, a.title, LEFT(COALESCE(a.body, ''), 12000) "
            "FROM article_digest d JOIN articles a USING (article_id) "
            f"{where_sql}"
        )
        rows = conn.execute(sql, tuple(params) if params else None).fetchall()
        extracted_rows: list[tuple[datetime, int, _RawDigestRow]] = []
        for (
            released_at,
            article_id,
            d_tickers,
            a_tickers,
            d_keywords,
            sentiment,
            event_type,
            source,
            title,
            body,
        ) in rows:
            di = _panel_day_for_released(panel, released_at)
            if di < 0:
                continue
            merged_tickers = tuple(
                dict.fromkeys(
                    [
                        *(str(t) for t in (d_tickers or ()) if t),
                        *(str(t) for t in (a_tickers or ()) if t),
                    ]
                )
            )
            ev_str = str(event_type or "other")
            src_str = str(source or "")
            title_str = str(title or "")
            body_str = str(body or "")
            codes = extract_8k_item_codes(title_str, body_str, src_str)
            if use_article_text_keywords:
                extracted = extract_article_keywords(
                    title_str,
                    body_str,
                    src_str,
                    event_type=ev_str,
                )
                if not extracted:
                    extracted = tuple(
                        str(k).strip() for k in (d_keywords or ()) if k and str(k).strip()
                    )
            else:
                extracted = tuple(
                    str(k).strip() for k in (d_keywords or ()) if k and str(k).strip()
                )
            extracted_rows.append(
                (
                    released_at,
                    int(article_id),
                    _RawDigestRow(
                        released_at=released_at,
                        day_idx=di,
                        tickers=merged_tickers,
                        keywords=extracted,
                        sentiment=float(sentiment),
                        event_type=ev_str,
                        item_codes=codes,
                    ),
                )
            )
        extracted_rows.sort(key=lambda r: (r[0], r[1]))
        return [r[2] for r in extracted_rows]

    sql = (
        "SELECT a.released_at, d.tickers, d.keywords, d.sentiment, d.event_type "
        "FROM article_digest d JOIN articles a USING (article_id) "
        f"{where_sql}ORDER BY a.released_at, d.article_id"
    )
    rows = conn.execute(sql, tuple(params) if params else None).fetchall()

    out = []
    for released_at, tickers, keywords, sentiment, event_type in rows:
        di = _panel_day_for_released(panel, released_at)
        if di < 0:
            continue
        out.append(
            _RawDigestRow(
                released_at=released_at,
                day_idx=di,
                tickers=tuple(str(t) for t in (tickers or ())),
                keywords=tuple(str(k).strip() for k in (keywords or ()) if k and str(k).strip()),
                sentiment=float(sentiment),
                event_type=str(event_type),
            )
        )
    return out


def _load_asset_metas(conn: psycopg.Connection, panel: VotePanel) -> list[AssetMeta]:
    """Load ``AssetMeta`` rows for every ``asset_id`` in ``panel``."""
    ids = [int(a) for a in panel.asset_ids]
    if not ids:
        return []
    rows = conn.execute(
        "SELECT asset_id, ticker, asset_class, gics_sector "
        "FROM assets WHERE asset_id = ANY(%s) ORDER BY asset_id",
        (ids,),
    ).fetchall()
    return [
        AssetMeta(
            asset_id=int(aid),
            ticker=str(ticker),
            asset_class=str(asset_class),
            gics_sector=None if gics_sector is None else str(gics_sector),
        )
        for aid, ticker, asset_class, gics_sector in rows
    ]


def _ticker_to_asset_id(assets: Sequence[AssetMeta]) -> dict[str, int]:
    """Map both exact ticker and crypto base ticker (e.g. ``BTC`` for ``BTC/USD``) to asset_id."""
    mapping: dict[str, int] = {}
    for a in assets:
        mapping[a.ticker] = a.asset_id
        if a.ticker.endswith("/USD"):
            mapping.setdefault(a.ticker.removesuffix("/USD"), a.asset_id)
    return mapping


def _digests_to_cnn2_records(
    raw_digests: Sequence[_RawDigestRow],
    ticker_map: dict[str, int],
) -> dict[int, list[ArticleDigestRecord]]:
    """Group raw digests into ``day_idx -> list[ArticleDigestRecord]``."""
    by_day: dict[int, list[ArticleDigestRecord]] = {}
    for row in raw_digests:
        aids = [ticker_map[t] for t in row.tickers if t in ticker_map]
        rec = ArticleDigestRecord(
            day_idx=row.day_idx,
            asset_ids=aids,
            keywords=row.keywords,
            sentiment=row.sentiment,
            event_type=row.event_type,
            item_codes=row.item_codes,
        )
        by_day.setdefault(row.day_idx, []).append(rec)
    return by_day


def load_pit_asset_weights(
    conn: psycopg.Connection,
    panel: VotePanel,
    *,
    lookback_days: int = 21,
    power: float = 0.75,
    clip_min: float = 0.1,
    clip_max: float = 15.0,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load strictly PIT trailing-ADV asset weights & mega-cap flags from ``raw_prices`` (1d).

    Only queries bars with ``released_at <= panel.dates[end_idx]`` (and ``>=`` a causal warmup
    floor when ``start_idx > 0``). Each bar is stamped onto the first panel day ``>= released_at``
    so future bars can never leak into earlier days.
    """
    n_t = panel.n_days
    n_a = panel.n_assets
    if n_t == 0 or n_a == 0:
        empty_w = np.ones((n_t, n_a), dtype=np.float32)
        empty_mc = np.zeros((n_t, n_a), dtype=bool)
        return {mkt: (empty_w, empty_mc) for mkt in MARKETS}

    hi = n_t - 1 if end_idx is None else min(int(end_idx), n_t - 1)
    lo = max(0, int(start_idx))
    max_asof = pd.Timestamp(panel.dates[hi]).tz_localize("UTC").to_pydatetime()

    clauses = ["timeframe = '1d'", "asset_id = ANY(%s)", "released_at <= %s"]
    params: list[Any] = [[int(a) for a in panel.asset_ids], max_asof]
    if lo > 0:
        warmup_idx = max(0, lo - int(lookback_days) - 10)
        min_asof = pd.Timestamp(panel.dates[warmup_idx]).tz_localize("UTC").to_pydatetime()
        clauses.append("released_at >= %s")
        params.append(min_asof)

    sql = (
        "SELECT asset_id, released_at, close, volume "
        "FROM raw_prices "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY released_at ASC"
    )
    rows = conn.execute(sql, tuple(params)).fetchall()

    aid_to_col = {int(aid): col for col, aid in enumerate(panel.asset_ids)}
    dv_panel = np.zeros((n_t, n_a), dtype=np.float32)
    for aid, released_at, close, volume in rows:
        if close is None or volume is None:
            continue
        c_f = float(close)
        v_f = float(volume)
        if not (np.isfinite(c_f) and np.isfinite(v_f)) or c_f <= 0.0 or v_f <= 0.0:
            continue
        col = aid_to_col.get(int(aid))
        if col is None:
            continue
        di = _panel_day_for_released(panel, released_at)
        if 0 <= di <= hi:
            dv_panel[di, col] = np.float32(c_f * v_f)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mkt in MARKETS:
        mask = panel.market_asset_mask(mkt)
        out[mkt] = compute_pit_asset_weights(
            dv_panel,
            mask,
            lookback_days=lookback_days,
            power=power,
            clip_min=clip_min,
            clip_max=clip_max,
        )
    return out


class _EmptyNewsFoldError(RuntimeError):
    """Raised when a pre-news walk-forward fold has no usable digest keywords."""


def _fit_transformer_keyword_vocab(
    raw_digests: Sequence[_RawDigestRow],
    fit_days: set[int],
    *,
    min_df: int = 5,
    max_vocab: int = 2000,
) -> dict[str, int]:
    """Fit 1-based closed keyword vocabulary strictly on ``fit_days`` (0 = padding).

    Caps hapax bloat via ``min_df`` (falling back to ``min_df=1`` if no term reaches ``min_df``)
    and ``max_vocab`` ordered by descending document frequency, then alphabetically.
    """
    df: Counter[str] = Counter()
    for r in raw_digests:
        if r.day_idx in fit_days:
            df.update(set(r.keywords))
    if not df:
        return {}
    kept = [t for t, c in df.items() if c >= max(1, int(min_df))]
    if not kept:
        kept = list(df.keys())
    kept.sort(key=lambda t: (-df[t], t))
    if max_vocab > 0:
        kept = kept[: int(max_vocab)]
    return {t: i + 1 for i, t in enumerate(kept)}


def _build_transformer_day_digests(
    raw_digests: Sequence[_RawDigestRow],
    keyword_to_id: dict[str, int],
    events: Sequence[str],
    n_sentiment_bins: int,
    *,
    roll_to_sessions: np.ndarray | None = None,
) -> dict[int, DigestWordTokens]:
    """Encode keywords per day into ``DigestWordTokens``.

    When ``roll_to_sessions`` (sorted equity session day indices) is provided, digests on
    non-session days (e.g. Saturday/Sunday) roll forward PIT-safely into the next session.
    """
    event_to_id = {e: i for i, e in enumerate(events)}
    default_event = event_to_id.get("other", 0)
    buckets: dict[int, tuple[list[int], list[int], list[int], list[float]]] = {}
    sess = (
        np.asarray(roll_to_sessions, dtype=np.int64)
        if roll_to_sessions is not None and len(roll_to_sessions) > 0
        else None
    )

    for row in raw_digests:
        target_day = row.day_idx
        if sess is not None:
            pos = int(np.searchsorted(sess, target_day, side="left"))
            if pos >= len(sess):
                continue
            target_day = int(sess[pos])
        ev_id = event_to_id.get(row.event_type, default_event)
        s_norm = (float(np.clip(row.sentiment, -1.0, 1.0)) + 1.0) * 0.5
        sent_id = int(np.clip(np.floor(s_norm * n_sentiment_bins), 0, n_sentiment_bins - 1))
        t_flag = 1.0 if row.tickers else 0.0
        for kw in row.keywords:
            kw_id = keyword_to_id.get(kw)
            if kw_id is None:
                continue
            kw_l, ev_l, se_l, tf_l = buckets.setdefault(target_day, ([], [], [], []))
            kw_l.append(kw_id)
            ev_l.append(ev_id)
            se_l.append(sent_id)
            tf_l.append(t_flag)

    return {
        di: DigestWordTokens(
            keyword_ids=np.asarray(kw_l, dtype=np.int64),
            event_ids=np.asarray(ev_l, dtype=np.int64),
            sentiment_ids=np.asarray(se_l, dtype=np.int64),
            ticker_flags=np.asarray(tf_l, dtype=np.float32),
        )
        for di, (kw_l, ev_l, se_l, tf_l) in buckets.items()
    }


def _load_polymarket_matrix(
    conn: psycopg.Connection,
    panel: VotePanel,
    buckets: Sequence[str],
    *,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(T, 6 * B)`` Polymarket features and ``(T, B)`` availability mask for ``panel``.

    When ``start_idx`` / ``end_idx`` are specified, only queries and computes features for
    ``panel.dates[start_idx : end_idx + 1]`` and leaves rows outside that slice as ``NaN`` / ``0``.
    """
    hi = panel.n_days - 1 if end_idx is None else min(int(end_idx), panel.n_days - 1)
    lo = max(0, int(start_idx))
    slice_dates = panel.dates[lo : hi + 1]
    asofs = [pd.Timestamp(d).tz_localize("UTC").to_pydatetime() for d in slice_dates]
    df = compute_polymarket_features(conn, asofs, buckets)
    n_cols = df.shape[1]
    avail_cols = [f"poly_{b}_available" for b in buckets]

    if lo == 0 and hi == panel.n_days - 1:
        return df.to_numpy(dtype=np.float32), df[avail_cols].to_numpy(dtype=np.float32)

    poly_full = np.full((panel.n_days, n_cols), np.nan, dtype=np.float32)
    avail_full = np.zeros((panel.n_days, len(buckets)), dtype=np.float32)
    poly_full[lo : hi + 1] = df.to_numpy(dtype=np.float32)
    avail_full[lo : hi + 1] = df[avail_cols].to_numpy(dtype=np.float32)
    return poly_full, avail_full


# ---------------------------------------------------------------- atomic file helpers
def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}.npy")
    np.save(tmp, arr)
    tmp.replace(path)


# ---------------------------------------------------------------- slot-specific builders
@dataclass
class _FoldArtifacts:
    dataset: StreamingDataset
    build_model: Callable[[], nn.Module]
    meta_extra: dict[str, Any]
    row_perm: np.ndarray | None = None
    cnn2_vocab: ClosedKeywordVocab | None = None
    transformer_vocab: dict[str, int] | None = None


def _slot_cfg(settings: Settings, slot: str) -> Any:
    return getattr(settings.config.models.votes, slot)


def _prepare_cnn1_market_fold(
    cfg: VoteCnn1Cfg,
    panel: VotePanel,
    day_indices: np.ndarray,
    markets: Sequence[str],
    fit_row_indices: np.ndarray,
    market: str,
    dropout: float,
    aux: dict[str, Any],
) -> _FoldArtifacts:
    """Build a dedicated 2-channel CNN #1 dataset + model for a single market (EXP-025)."""
    cs_tables = aux.get("cnn1_cs_tables")
    if cfg.row_mode == "cross_section" and cs_tables is None:
        cs_tables = build_market_cross_section_tables(panel)
        aux["cnn1_cs_tables"] = cs_tables

    row_perm: np.ndarray | None = None
    if cfg.row_mode == "cross_section" and cs_tables is not None:
        fit_days = np.unique(day_indices[fit_row_indices])
        active_cols = active_market_row_indices(
            cs_tables[market][0],
            fit_days,
            specs=cs_tables[market][1],
            drop_families=tuple(getattr(cfg, "drop_constant_families", ())),
        )
        if len(active_cols) > 0:
            row_perm = active_cols
    elif cfg.row_order == "correlation":
        row_perm = compute_correlation_row_order(panel, day_indices[fit_row_indices])

    ds = Cnn1VoteDataset(
        panel,
        day_indices,
        markets,
        window_days=cfg.window_days,
        row_order=cfg.row_order,
        custom_row_perm=row_perm,
        return_dict=True,
        row_mode=cfg.row_mode,
        cs_tables=cs_tables,
        include_market_flag=False,
    )
    n_rows = ds.n_rows
    return _FoldArtifacts(
        dataset=ds,
        build_model=lambda: VoteCnn1(2, cfg, dropout=dropout, n_rows=n_rows),
        meta_extra={
            "in_channels": 2,
            "n_rows": n_rows,
            "window_days": cfg.window_days,
            "row_order": cfg.row_order,
            "row_mode": cfg.row_mode,
            "separate_market_models": True,
            "scaler_mode": str(getattr(cfg, "scaler_mode", "pixel")),
            "warmup_frac": float(getattr(cfg, "warmup_frac", 0.0)),
            "class_weight_mode": str(getattr(cfg, "class_weight_mode", "none")),
            "directional_loss_weight": float(getattr(cfg, "directional_loss_weight", 0.0)),
        },
        row_perm=row_perm,
    )


def _prepare_cnn2_market_fold(
    cfg: VoteCnn2Cfg,
    panel: VotePanel,
    day_indices: np.ndarray,
    markets: Sequence[str],
    fit_row_indices: np.ndarray,
    market: str,
    dropout: float,
    aux: dict[str, Any],
    *,
    targets_y: np.ndarray | None = None,
) -> _FoldArtifacts:
    """Build a dedicated single-market CNN #2 dataset, PIT vocab (if keywords mode), and model."""
    ordered_assets: list[AssetMeta] = aux["ordered_assets_by_market"][market]
    records_by_day: dict[int, list[ArticleDigestRecord]] = aux["records_by_day_by_market"][market]
    fit_days = {int(d) for d in day_indices[fit_row_indices]}
    feature_mode = str(getattr(cfg, "feature_mode", "keywords"))
    include_ctx = bool(getattr(cfg, "include_market_context", False))

    if feature_mode == "structured_events":
        has_any_news = any(
            rec.asset_ids for d in fit_days for rec in records_by_day.get(d, ())
        )
        if not has_any_news:
            raise _EmptyNewsFoldError(
                f"cnn2 {market!r} fit fold has no structured-event digests in article_digest"
            )
        w_map = aux.get("asset_weights_by_market") or {}
        asset_weights, is_megacap = w_map.get(market, (None, None))
        ds_se = Cnn2StructuredEventDataset(
            ordered_assets=ordered_assets,
            records_by_day=records_by_day,
            day_indices=day_indices,
            markets=markets,
            window_days=cfg.window_days,
            panel=panel,
            asset_weights=asset_weights,
            is_megacap=is_megacap,
            market=market,
            include_market_context=include_ctx,
            intensity_z_window=int(getattr(cfg, "intensity_z_window", 20)),
        )
        n_feat = ds_se.n_features

        def _build_se() -> nn.Module:
            return VoteCnn2(
                in_channels=CNN2_NUM_CHANNELS,
                cfg=cfg,
                dropout=dropout,
                include_market_flag=False,
                n_features=n_feat,
            )

        return _FoldArtifacts(
            dataset=ds_se,
            build_model=_build_se,
            meta_extra={
                "in_channels": CNN2_NUM_CHANNELS,
                "n_features": n_feat,
                "temporal_1d": True,
                "feature_mode": feature_mode,
                "weight_lookback_days": int(getattr(cfg, "weight_lookback_days", 21)),
                "weight_power": float(getattr(cfg, "weight_power", 0.75)),
                "weight_clip_min": float(getattr(cfg, "weight_clip_min", 0.1)),
                "weight_clip_max": float(getattr(cfg, "weight_clip_max", 15.0)),
                "intensity_z_window": int(getattr(cfg, "intensity_z_window", 20)),
                "include_market_context": include_ctx,
                "window_days": cfg.window_days,
                "separate_market_models": True,
                "use_article_text_keywords": False,
                "scaler_mode": str(getattr(cfg, "scaler_mode", "per_row")),
                "ordered_assets": [
                    {
                        "asset_id": a.asset_id,
                        "ticker": a.ticker,
                        "asset_class": a.asset_class,
                        "gics_sector": a.gics_sector,
                    }
                    for a in ordered_assets
                ],
            },
            cnn2_vocab=None,
        )

    fit_records = [
        rec
        for d in sorted(fit_days)
        for rec in records_by_day.get(d, ())
        if rec.asset_ids and rec.keywords
    ]

    fit_y: np.ndarray | None = None
    if targets_y is not None and fit_records:
        day_y: dict[int, int] = {}
        for ri in fit_row_indices:
            r_i = int(ri)
            day_y[int(day_indices[r_i])] = int(targets_y[r_i])
        aligned_recs: list[ArticleDigestRecord] = []
        aligned_y: list[int] = []
        for rec in fit_records:
            yi_opt = day_y.get(rec.day_idx)
            if yi_opt is not None:
                aligned_recs.append(rec)
                aligned_y.append(yi_opt)
        if aligned_recs:
            fit_records = aligned_recs
            fit_y = np.asarray(aligned_y, dtype=np.int64)

    min_df = int(getattr(cfg, "min_df", 1))
    vocab = ClosedKeywordVocab.fit(fit_records, top_k=cfg.vocab_top_k, y=fit_y, min_df=min_df)
    if len(vocab) == 0 and min_df > 1:
        vocab = ClosedKeywordVocab.fit(fit_records, top_k=cfg.vocab_top_k, y=fit_y, min_df=1)
    if len(vocab) == 0:
        raise _EmptyNewsFoldError(
            f"cnn2 {market!r} fit fold has no closed-vocab keywords in article_digest"
        )

    temporal_1d = bool(getattr(cfg, "temporal_1d", False))
    include_ctx = bool(getattr(cfg, "include_market_context", False))
    if temporal_1d:
        ds: StreamingDataset = Cnn2Temporal1dDataset(
            vocab=vocab,
            ordered_assets=ordered_assets,
            records_by_day=records_by_day,
            day_indices=day_indices,
            markets=markets,
            window_days=cfg.window_days,
            panel=panel,
            include_market_context=include_ctx,
            market=market,
        )
        n_feat = ds.n_features

        def _build_1d() -> nn.Module:
            return VoteCnn2(
                in_channels=CNN2_NUM_CHANNELS,
                cfg=cfg,
                dropout=dropout,
                include_market_flag=False,
                n_features=n_feat,
            )

        build_fn: Callable[[], nn.Module] = _build_1d
    else:
        log1p_ch = str(getattr(cfg, "scaler_mode", "pixel")) == "per_channel_log1p"
        ds = Cnn2VoteDataset(
            vocab=vocab,
            ordered_assets=ordered_assets,
            records_by_day=records_by_day,
            day_indices=day_indices,
            markets=markets,
            window_days=cfg.window_days,
            log1p_count_channels=log1p_ch,
        )
        n_feat = 0

        def _build_2d() -> nn.Module:
            return VoteCnn2(
                in_channels=CNN2_NUM_CHANNELS,
                cfg=cfg,
                dropout=dropout,
                include_market_flag=False,
            )

        build_fn = _build_2d
    return _FoldArtifacts(
        dataset=ds,
        build_model=build_fn,
        meta_extra={
            "in_channels": CNN2_NUM_CHANNELS,
            "n_features": n_feat,
            "temporal_1d": temporal_1d,
            "include_market_context": include_ctx,
            "window_days": cfg.window_days,
            "separate_market_models": True,
            "use_article_text_keywords": bool(getattr(cfg, "use_article_text_keywords", False)),
            "scaler_mode": str(getattr(cfg, "scaler_mode", "pixel")),
            "ordered_assets": [
                {
                    "asset_id": a.asset_id,
                    "ticker": a.ticker,
                    "asset_class": a.asset_class,
                    "gics_sector": a.gics_sector,
                }
                for a in ordered_assets
            ],
        },
        cnn2_vocab=vocab,
    )


def _filter_inner_by_market(
    inner: Inner,
    markets: Sequence[str],
    market: str,
) -> Inner:
    """Restrict an ``Inner`` split to row indices belonging to ``market``."""
    mkt_arr = np.asarray(markets)
    return Inner(
        fit=inner.fit[mkt_arr[inner.fit] == market],
        val=inner.val[mkt_arr[inner.val] == market],
        cal=inner.cal[mkt_arr[inner.cal] == market],
    )


def _prepare_fold(
    slot: str,
    settings: Settings,
    panel: VotePanel,
    day_indices: np.ndarray,
    markets: Sequence[str],
    fit_row_indices: np.ndarray,
    dropout: float,
    aux: dict[str, Any],
    *,
    targets_y: np.ndarray | None = None,
) -> _FoldArtifacts:
    """Build fold-local dataset & model factory using only ``fit_row_indices`` for fitting."""
    cfg = _slot_cfg(settings, slot)

    if slot == "mlp":
        assert isinstance(cfg, VoteMlpCfg)
        input_mode = str(getattr(cfg, "input_mode", "cross_section"))
        sep_heads = bool(getattr(cfg, "separate_market_heads", False))
        cs_tables = aux.get("mlp_cs_tables")
        if input_mode == "cross_section" and cs_tables is None:
            cs_tables = build_mlp_cross_section_tables(panel)
            aux["mlp_cs_tables"] = cs_tables
        ds = MlpVoteDataset(
            panel,
            day_indices,
            markets,
            window_days=cfg.window_days,
            input_mode=input_mode,
            return_dict=sep_heads,
            cs_tables=cs_tables,
        )
        in_dim = ds.in_dim
        return _FoldArtifacts(
            dataset=ds,
            build_model=lambda: VoteMlp(in_dim, cfg, dropout=dropout),
            meta_extra={
                "in_dim": in_dim,
                "window_days": cfg.window_days,
                "input_mode": input_mode,
                "separate_market_heads": sep_heads,
            },
        )

    if slot == "cnn1":
        assert isinstance(cfg, VoteCnn1Cfg)
        row_perm: np.ndarray | None = None
        cs_tables = aux.get("cnn1_cs_tables")
        if cfg.row_mode == "cross_section" and cs_tables is None:
            cs_tables = build_market_cross_section_tables(panel)
            aux["cnn1_cs_tables"] = cs_tables
        if cfg.row_order == "correlation":
            if cfg.row_mode == "full":
                row_perm = compute_correlation_row_order(panel, day_indices[fit_row_indices])
            elif cs_tables is not None:
                cs_mat = cs_tables["equity"][0][np.unique(day_indices[fit_row_indices])]
                cs_clean = np.nan_to_num(cs_mat, nan=0.0)
                n_c = cs_clean.shape[1]
                if n_c <= 2:
                    row_perm = np.arange(n_c, dtype=np.int64)
                else:
                    # Simple variance-safe correlation order on compact cross-section columns.
                    centered = cs_clean - cs_clean.mean(axis=0, keepdims=True)
                    norms = np.linalg.norm(centered, axis=0, keepdims=True)
                    unit = np.divide(centered, np.where(norms > 1e-8, norms, 1.0))
                    corr = np.clip(unit.T @ unit, -1.0, 1.0)
                    row_perm = np.argsort(-corr.mean(axis=1)).astype(np.int64)
        ds = Cnn1VoteDataset(
            panel,
            day_indices,
            markets,
            window_days=cfg.window_days,
            row_order=cfg.row_order,
            custom_row_perm=row_perm,
            return_dict=True,
            row_mode=cfg.row_mode,
            cs_tables=cs_tables,
        )
        n_rows = ds.n_rows
        return _FoldArtifacts(
            dataset=ds,
            build_model=lambda: VoteCnn1(3, cfg, dropout=dropout, n_rows=n_rows),
            meta_extra={
                "in_channels": 3,
                "n_rows": n_rows,
                "window_days": cfg.window_days,
                "row_order": cfg.row_order,
                "row_mode": cfg.row_mode,
                "has_row_perm": row_perm is not None,
                "scaler_mode": str(getattr(cfg, "scaler_mode", "pixel")),
                "warmup_frac": float(getattr(cfg, "warmup_frac", 0.0)),
                "class_weight_mode": str(getattr(cfg, "class_weight_mode", "none")),
                "directional_loss_weight": float(getattr(cfg, "directional_loss_weight", 0.0)),
            },
            row_perm=row_perm,
        )

    if slot == "polymarket":
        assert isinstance(cfg, VotePolymarketCfg)
        poly_features: np.ndarray = aux["poly_features"]
        buckets: list[str] = aux["buckets"]
        input_mode = str(getattr(cfg, "input_mode", "cross_section"))
        sep_heads = bool(getattr(cfg, "separate_market_heads", False))
        cs_tables = aux.get("mlp_cs_tables")
        if input_mode == "cross_section" and cs_tables is None:
            cs_tables = build_mlp_cross_section_tables(panel)
            aux["mlp_cs_tables"] = cs_tables
        ds = PolymarketVoteDataset(
            panel,
            poly_features,
            day_indices,
            markets,
            window_days=cfg.window_days,
            input_mode=input_mode,
            return_dict=sep_heads,
            cs_tables=cs_tables,
        )
        in_dim = ds.in_dim
        poly_dim = ds.poly_dim
        return _FoldArtifacts(
            dataset=ds,
            build_model=lambda: VotePolymarket(in_dim, cfg, dropout=dropout, poly_dim=poly_dim),
            meta_extra={
                "in_dim": in_dim,
                "poly_dim": poly_dim,
                "window_days": cfg.window_days,
                "buckets": buckets,
                "input_mode": input_mode,
                "separate_market_heads": sep_heads,
            },
        )

    if slot == "transformer":
        assert isinstance(cfg, VoteTransformerCfg)
        raw_digests: list[_RawDigestRow] = aux["raw_digests"]
        events = list(settings.config.models.llm.events)
        n_sentiment_bins = int(settings.config.models.llm.sentiment_bins)
        fit_days = {int(d) for d in day_indices[fit_row_indices]}
        kw_to_id = _fit_transformer_keyword_vocab(
            raw_digests,
            fit_days,
            min_df=cfg.vocab_min_df,
            max_vocab=cfg.vocab_max_size,
        )
        vocab_size = max(2, len(kw_to_id) + 1)
        day_digests = _build_transformer_day_digests(
            raw_digests, kw_to_id, events, n_sentiment_bins
        )
        eq_sessions = panel.equity_session_indices()
        equity_day_digests = (
            _build_transformer_day_digests(
                raw_digests,
                kw_to_id,
                events,
                n_sentiment_bins,
                roll_to_sessions=eq_sessions,
            )
            if len(eq_sessions) < panel.n_days
            else day_digests
        )
        asset_means = aux.get("transformer_asset_means")
        if asset_means is None and panel.n_asset_features > 0:
            asset_means = precompute_daily_asset_means(panel)
            aux["transformer_asset_means"] = asset_means
        ds = TransformerVoteDataset(
            panel,
            day_digests,
            day_indices,
            markets,
            window_days=cfg.window_days,
            precomputed_asset_means=asset_means,
            equity_day_digests=equity_day_digests,
            max_digest_tokens=cfg.max_digest_tokens,
            digest_len_bucket=cfg.digest_len_bucket,
        )
        n_num = ds.n_num_features
        n_events = len(events)
        return _FoldArtifacts(
            dataset=ds,
            build_model=lambda: VoteTransformer(
                n_num_features=n_num,
                vocab_size=vocab_size,
                n_events=n_events,
                n_sentiment_bins=n_sentiment_bins,
                cfg=cfg,
                dropout=dropout,
            ),
            meta_extra={
                "n_num_features": n_num,
                "vocab_size": vocab_size,
                "n_events": n_events,
                "n_sentiment_bins": n_sentiment_bins,
                "events": events,
                "window_days": cfg.window_days,
                "max_digest_tokens": cfg.max_digest_tokens,
                "digest_len_bucket": cfg.digest_len_bucket,
                "separate_market_heads": bool(getattr(cfg, "separate_market_heads", False)),
            },
            transformer_vocab=kw_to_id,
        )

    if slot == "cnn2":
        assert isinstance(cfg, VoteCnn2Cfg)
        ordered_assets: list[AssetMeta] = aux["ordered_assets"]
        records_by_day: dict[int, list[ArticleDigestRecord]] = aux["records_by_day"]
        fit_days = {int(d) for d in day_indices[fit_row_indices]}
        fit_records = [rec for d in sorted(fit_days) for rec in records_by_day.get(d, ())]

        # Align per-record targets for chi² keyword selection when labels are available.
        fit_y: np.ndarray | None = None
        if targets_y is not None and fit_records:
            crypto_aids = {a.asset_id for a in ordered_assets if a.asset_class.lower() == "crypto"}
            day_mkt_y: dict[tuple[int, str], int] = {}
            day_any_y: dict[int, int] = {}
            for ri in fit_row_indices:
                r_i = int(ri)
                di_i = int(day_indices[r_i])
                mkt_i = str(markets[r_i]).lower()
                yi = int(targets_y[r_i])
                day_mkt_y[(di_i, mkt_i)] = yi
                day_any_y.setdefault(di_i, yi)
            aligned_recs: list[ArticleDigestRecord] = []
            aligned_y: list[int] = []
            for rec in fit_records:
                is_crypto = bool(rec.asset_ids) and all(aid in crypto_aids for aid in rec.asset_ids)
                pref_mkt = "crypto" if is_crypto else "equity"
                yi_opt = day_mkt_y.get((rec.day_idx, pref_mkt), day_any_y.get(rec.day_idx))
                if yi_opt is not None:
                    aligned_recs.append(rec)
                    aligned_y.append(yi_opt)
            if aligned_recs:
                fit_records = aligned_recs
                fit_y = np.asarray(aligned_y, dtype=np.int64)

        min_df = int(getattr(cfg, "min_df", 1))
        vocab = ClosedKeywordVocab.fit(fit_records, top_k=cfg.vocab_top_k, y=fit_y, min_df=min_df)
        if len(vocab) == 0 and min_df > 1:
            vocab = ClosedKeywordVocab.fit(fit_records, top_k=cfg.vocab_top_k, y=fit_y, min_df=1)
        if len(vocab) == 0:
            raise _EmptyNewsFoldError(
                "cnn2 fit fold has no closed-vocab keywords in article_digest"
            )
        log1p_ch = str(getattr(cfg, "scaler_mode", "pixel")) == "per_channel_log1p"
        ds = Cnn2VoteDataset(
            vocab=vocab,
            ordered_assets=ordered_assets,
            records_by_day=records_by_day,
            day_indices=day_indices,
            markets=markets,
            window_days=cfg.window_days,
            log1p_count_channels=log1p_ch,
        )
        return _FoldArtifacts(
            dataset=ds,
            build_model=lambda: VoteCnn2(
                in_channels=CNN2_NUM_CHANNELS, cfg=cfg, dropout=dropout
            ),
            meta_extra={
                "in_channels": CNN2_NUM_CHANNELS,
                "window_days": cfg.window_days,
                "use_article_text_keywords": bool(getattr(cfg, "use_article_text_keywords", False)),
                "scaler_mode": str(getattr(cfg, "scaler_mode", "pixel")),
                "ordered_assets": [
                    {
                        "asset_id": a.asset_id,
                        "ticker": a.ticker,
                        "asset_class": a.asset_class,
                        "gics_sector": a.gics_sector,
                    }
                    for a in ordered_assets
                ],
            },
            cnn2_vocab=vocab,
        )

    raise ValueError(f"unsupported vote slot {slot!r}")


# ---------------------------------------------------------------- walk-forward fit
def fit_slot(
    conn: psycopg.Connection,
    settings: Settings,
    slot: str,
    *,
    panel_dir: Path | None = None,
    root: Path | None = None,
    allow_short_history: bool = False,
    now: datetime | None = None,
    skip_resource_check: bool = False,
    panel: VotePanel | None = None,
    targets: VoteTargets | None = None,
    gpus: Sequence[int] | None = None,
    fold_worker: bool = False,
    ckpt_dir_override: Path | None = None,
    llm_version_override: int | None = None,
) -> dict[str, Any]:
    """Run walk-forward OOF training, evaluate, and register artifacts (never activates)."""
    model_name = model_name_for_slot(slot)
    if not skip_resource_check:
        check_start(settings.config.models.resources, now or datetime.now(UTC))

    resolved_panel_dir = resolve_panel_dir(settings, panel_dir)
    if panel is None:
        panel = open_vote_panel(resolved_panel_dir)
    if targets is None:
        targets = load_market_cash_targets(conn, settings, panel)
    if len(targets) == 0:
        raise RuntimeError(f"no market_cash targets available for vote slot {slot!r}")

    cfg = _slot_cfg(settings, slot)
    ms = settings.config.models.for_slot(slot)
    plan = detect(ms.gpu, ms.compile)
    use_scaler = True
    micro_batch = int(cfg.micro_batch)
    res_cfg = None if skip_resource_check else settings.config.models.resources
    val_cfg = settings.config.validation
    holdout_start_d = np.datetime64(val_cfg.holdout.start, "D")
    holdout_cutoff_utc = datetime.combine(val_cfg.holdout.start, datetime.min.time(), tzinfo=UTC)

    # Load slot-specific auxiliary inputs & enforce history guards strictly on pre-holdout dates.
    aux: dict[str, Any] = {}
    llm_pin: tuple[str, int] | None = None
    if slot == "polymarket":
        buckets = sorted(settings.config.collect.polymarket.buckets)
        pre_days = panel.dates.astype("datetime64[D]") < holdout_start_d
        last_pre_day = int(np.flatnonzero(pre_days)[-1]) if np.any(pre_days) else -1
        if last_pre_day >= 0:
            poly_features, avail_mask = _load_polymarket_matrix(
                conn, panel, buckets, start_idx=0, end_idx=last_pre_day
            )
            meets, span_months = check_polymarket_history_months(
                panel.dates[pre_days], avail_mask[pre_days], cfg.min_months
            )
        else:
            poly_features = np.full((panel.n_days, 6 * len(buckets)), np.nan, dtype=np.float32)
            meets, span_months = False, 0.0
        if not meets and not allow_short_history:
            raise RuntimeError(
                f"polymarket history {span_months:.2f} months < required {cfg.min_months} months "
                "(pass allow_short_history=True / --allow-short-history for smoke tests)"
            )
        aux["poly_features"] = poly_features
        aux["buckets"] = buckets
    elif slot in ("transformer", "cnn2"):
        llm_pin = (
            ("llm_news", int(llm_version_override))
            if llm_version_override is not None
            else _resolve_llm_model_version(conn)
        )
        use_text_kw = slot == "cnn2" and bool(getattr(cfg, "use_article_text_keywords", False))
        cnn2_feature_mode = (
            str(getattr(cfg, "feature_mode", "keywords")) if slot == "cnn2" else "keywords"
        )
        raw_digests = _load_raw_digests(
            conn,
            panel,
            llm_model=llm_pin[0] if llm_pin is not None else None,
            llm_version=llm_pin[1] if llm_pin is not None else None,
            max_asof_exclusive=holdout_cutoff_utc,
            use_article_text_keywords=use_text_kw,
            extract_8k_items=(slot == "cnn2" and cnn2_feature_mode == "structured_events"),
        )
        digest_dates = [r.released_at for r in raw_digests]
        meets, span_months = check_news_history_months(digest_dates, cfg.min_news_months)
        if not meets and not allow_short_history:
            raise RuntimeError(
                f"{slot} news history {span_months:.2f} months < required "
                f"{cfg.min_news_months} months "
                "(pass allow_short_history=True / --allow-short-history for smoke tests)"
            )
        aux["raw_digests"] = raw_digests
        if slot == "cnn2":
            metas = _load_asset_metas(conn, panel)
            ordered_assets = order_cnn2_assets(
                metas, include_crypto_rows=cfg.include_crypto_rows
            )
            ticker_map = _ticker_to_asset_id(ordered_assets)
            aux["ordered_assets"] = ordered_assets
            aux["records_by_day"] = _digests_to_cnn2_records(raw_digests, ticker_map)
            if bool(getattr(cfg, "separate_market_models", False)):
                by_mkt_assets = {mkt: order_cnn2_market_assets(metas, mkt) for mkt in MARKETS}
                aux["ordered_assets_by_market"] = by_mkt_assets
                aux["records_by_day_by_market"] = {
                    mkt: _digests_to_cnn2_records(raw_digests, _ticker_to_asset_id(m_assets))
                    for mkt, m_assets in by_mkt_assets.items()
                }
            if cnn2_feature_mode == "structured_events":
                pre_days = panel.dates.astype("datetime64[D]") < holdout_start_d
                last_pre_day = int(np.flatnonzero(pre_days)[-1]) if np.any(pre_days) else -1
                if last_pre_day >= 0:
                    aux["asset_weights_by_market"] = load_pit_asset_weights(
                        conn,
                        panel,
                        lookback_days=int(getattr(cfg, "weight_lookback_days", 21)),
                        power=float(getattr(cfg, "weight_power", 0.75)),
                        clip_min=float(getattr(cfg, "weight_clip_min", 0.1)),
                        clip_max=float(getattr(cfg, "weight_clip_max", 15.0)),
                        start_idx=0,
                        end_idx=last_pre_day,
                    )

    folds = list(walk_forward(targets.decision, targets.known, val_cfg))
    if not folds:
        raise RuntimeError(f"walk_forward produced 0 folds for vote slot {slot!r}")

    used_folds: list[Any] = []
    fold_preds: list[np.ndarray] = []
    oof_rows: list[tuple[int, datetime, str, float, float, float]] = []

    meta_path = resolved_panel_dir / "meta.json"
    raw_asset_path = resolved_panel_dir / "raw_asset.npy"
    panel_meta_sha = (
        hashlib.sha256(meta_path.read_bytes()).hexdigest() if meta_path.exists() else ""
    )
    raw_stat = raw_asset_path.stat() if raw_asset_path.exists() else None
    adj_asset_path = resolved_panel_dir / "adj_asset.npy"
    adj_stat = adj_asset_path.stat() if adj_asset_path.exists() else None
    ckpt_key = hashlib.sha256(
        json.dumps(
            {
                "slot": slot,
                "cfg": cfg.model_dump(mode="json"),
                "ms": ms.model_dump(mode="json"),
                "val_cfg": val_cfg.model_dump(mode="json"),
                "label_version": int(settings.config.labels.version),
                "n_targets": len(targets),
                "holdout": str(val_cfg.holdout.start),
                "n_days": panel.n_days,
                "panel_meta_sha": panel_meta_sha,
                "raw_asset_size": raw_stat.st_size if raw_stat is not None else 0,
                "raw_asset_mtime_ns": raw_stat.st_mtime_ns if raw_stat is not None else 0,
                "adj_asset_mtime_ns": adj_stat.st_mtime_ns if adj_stat is not None else 0,
                "llm_pin": list(llm_pin) if llm_pin is not None else None,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    ckpt_dir = (
        ckpt_dir_override
        if ckpt_dir_override is not None
        else resolved_panel_dir.parent / "vote_ckpt" / f"{slot}_{ckpt_key}"
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fold_queue = FoldWorkQueue(ckpt_dir, [f.id for f in folds], done_suffix=".npy")
    folds_by_id = {f.id: (pos, f) for pos, f in enumerate(folds, 1)}

    def _train_seeds(
        art: _FoldArtifacts,
        inner_sp: Any,
        base_seed: int,
    ) -> list[FittedStreaming]:
        if slot == "cnn1":
            cw_mode = str(getattr(cfg, "class_weight_mode", "none"))
            dir_w = float(getattr(cfg, "directional_loss_weight", 0.0))
            focal_g = float(getattr(cfg, "focal_gamma", 0.0))
            aux_w = float(getattr(cfg, "aux_ret_loss_weight", 0.0))
            sc_mode = str(getattr(cfg, "scaler_mode", "pixel"))
            wf = float(getattr(cfg, "warmup_frac", 0.0))
            if (
                cw_mode != "none"
                or dir_w > 0.0
                or focal_g > 0.0
                or aux_w > 0.0
                or sc_mode != "pixel"
                or wf > 0.0
            ):
                return train_cnn1_seeds(
                    art.build_model,
                    art.dataset,
                    targets.y,
                    inner_sp,
                    ms,
                    plan,
                    base_seed=base_seed,
                    batch_size=micro_batch,
                    use_scaler=use_scaler,
                    class_weight_mode=cw_mode,
                    directional_loss_weight=dir_w,
                    focal_gamma=focal_g,
                    y_cont=targets.y_cont,
                    aux_ret_loss_weight=aux_w,
                    scaler_mode=sc_mode,
                    warmup_frac=wf,
                    resources_cfg=res_cfg,
                )
        elif slot == "cnn2":
            cw_mode = str(getattr(cfg, "class_weight_mode", "none"))
            dir_w = float(getattr(cfg, "directional_loss_weight", 0.0))
            focal_g = float(getattr(cfg, "focal_gamma", 0.0))
            aux_w = float(getattr(cfg, "aux_ret_loss_weight", 0.0))
            sc_mode = str(getattr(cfg, "scaler_mode", "pixel"))
            wf = float(getattr(cfg, "warmup_frac", 0.0))
            if (
                cw_mode != "none"
                or dir_w > 0.0
                or focal_g > 0.0
                or aux_w > 0.0
                or sc_mode != "pixel"
                or wf > 0.0
            ):
                return train_cnn2_seeds(
                    art.build_model,
                    art.dataset,
                    targets.y,
                    inner_sp,
                    ms,
                    plan,
                    base_seed=base_seed,
                    batch_size=micro_batch,
                    use_scaler=use_scaler,
                    class_weight_mode=cw_mode,
                    directional_loss_weight=dir_w,
                    focal_gamma=focal_g,
                    y_cont=targets.y_cont,
                    aux_ret_loss_weight=aux_w,
                    scaler_mode=sc_mode,
                    warmup_frac=wf,
                    resources_cfg=res_cfg,
                )
        elif slot == "transformer":
            aux_w = float(getattr(cfg, "aux_ret_loss_weight", 0.0))
            if aux_w > 0.0:
                return train_transformer_seeds(
                    art.build_model,
                    art.dataset,
                    targets.y,
                    inner_sp,
                    ms,
                    plan,
                    base_seed=base_seed,
                    batch_size=micro_batch,
                    use_scaler=use_scaler,
                    y_cont=targets.y_cont,
                    aux_ret_loss_weight=aux_w,
                    resources_cfg=res_cfg,
                )
        return train_streaming_seeds(
            art.build_model,
            art.dataset,
            targets.y,
            inner_sp,
            ms,
            plan,
            base_seed=base_seed,
            batch_size=micro_batch,
            use_scaler=use_scaler,
            resources_cfg=res_cfg,
        )

    def _run_one_fold(fold_pos: int, fold: Any) -> np.ndarray | None:
        fold_ckpt = fold_queue.done_path(fold.id)
        inner = inner_split(
            targets.decision,
            targets.known,
            fold.train_idx,
            ms.val_frac,
            ms.cal_frac,
            val_cfg.holdout,
        )
        if slot == "cnn1" and bool(getattr(cfg, "separate_market_models", False)):
            assert isinstance(cfg, VoteCnn1Cfg)
            preds = np.full((len(fold.test_idx), 3), 1.0 / 3.0, dtype=np.float64)
            mkt_arr = np.asarray(targets.markets)
            for m_idx, mkt in enumerate(MARKETS):
                mkt_inner = _filter_inner_by_market(inner, targets.markets, mkt)
                test_local = np.flatnonzero(mkt_arr[fold.test_idx] == mkt)
                if len(mkt_inner.fit) == 0 or len(test_local) == 0:
                    continue
                mkt_art = _prepare_cnn1_market_fold(
                    cfg,
                    panel,
                    targets.day_indices,
                    targets.markets,
                    mkt_inner.fit,
                    mkt,
                    ms.dropout,
                    aux,
                )
                fits = _train_seeds(
                    mkt_art,
                    mkt_inner,
                    base_seed=(fold.id * 2 + m_idx) * ms.seeds,
                )
                mkt_preds = predict_streaming_ensemble(
                    fits, mkt_art.dataset, fold.test_idx[test_local], micro_batch
                )
                preds[test_local] = mkt_preds
                del fits, mkt_art
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            tmp_ckpt = fold_ckpt.with_name(fold_ckpt.name + f".tmp{os.getpid()}.npy")
            np.save(tmp_ckpt, preds)
            tmp_ckpt.replace(fold_ckpt)
            print(
                f"vote_fold_done slot={slot} fold={fold_pos}/{len(folds)} "
                f"id={fold.id} n_test={len(fold.test_idx)} pid={os.getpid()} split_mkt=True",
                flush=True,
            )
            return preds
        if slot == "cnn2" and bool(getattr(cfg, "separate_market_models", False)):
            assert isinstance(cfg, VoteCnn2Cfg)
            preds = np.full((len(fold.test_idx), 3), 1.0 / 3.0, dtype=np.float64)
            mkt_arr = np.asarray(targets.markets)
            trained_any = False
            for m_idx, mkt in enumerate(MARKETS):
                mkt_inner = _filter_inner_by_market(inner, targets.markets, mkt)
                test_local = np.flatnonzero(mkt_arr[fold.test_idx] == mkt)
                if len(mkt_inner.fit) == 0 or len(test_local) == 0:
                    continue
                try:
                    mkt_art = _prepare_cnn2_market_fold(
                        cfg,
                        panel,
                        targets.day_indices,
                        targets.markets,
                        mkt_inner.fit,
                        mkt,
                        ms.dropout,
                        aux,
                        targets_y=targets.y,
                    )
                except _EmptyNewsFoldError:
                    continue
                trained_any = True
                fits = _train_seeds(
                    mkt_art,
                    mkt_inner,
                    base_seed=(fold.id * 2 + m_idx) * ms.seeds,
                )
                mkt_preds = predict_streaming_ensemble(
                    fits, mkt_art.dataset, fold.test_idx[test_local], micro_batch
                )
                preds[test_local] = mkt_preds
                del fits, mkt_art
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if not trained_any:
                log.warning(
                    "vote_fold_skipped_empty_news",
                    extra={"slot": slot, "fold_id": fold.id, "reason": "empty_news_both_markets"},
                )
                fold_queue.mark_skipped(fold.id, "empty_news_both_markets")
                print(
                    f"vote_fold_skipped slot={slot} fold={fold_pos}/{len(folds)} "
                    f"id={fold.id} reason=empty_news",
                    flush=True,
                )
                return None
            tmp_ckpt = fold_ckpt.with_name(fold_ckpt.name + f".tmp{os.getpid()}.npy")
            np.save(tmp_ckpt, preds)
            tmp_ckpt.replace(fold_ckpt)
            print(
                f"vote_fold_done slot={slot} fold={fold_pos}/{len(folds)} "
                f"id={fold.id} n_test={len(fold.test_idx)} pid={os.getpid()} split_mkt=True",
                flush=True,
            )
            return preds
        try:
            fold_art = _prepare_fold(
                slot,
                settings,
                panel,
                targets.day_indices,
                targets.markets,
                inner.fit,
                ms.dropout,
                aux,
                targets_y=targets.y,
            )
        except _EmptyNewsFoldError as exc:
            log.warning(
                "vote_fold_skipped_empty_news",
                extra={"slot": slot, "fold_id": fold.id, "reason": str(exc)},
            )
            fold_queue.mark_skipped(fold.id, str(exc))
            print(
                f"vote_fold_skipped slot={slot} fold={fold_pos}/{len(folds)} "
                f"id={fold.id} reason=empty_news",
                flush=True,
            )
            return None
        fits = _train_seeds(fold_art, inner, base_seed=fold.id * ms.seeds)
        preds = predict_streaming_ensemble(fits, fold_art.dataset, fold.test_idx, micro_batch)
        # Free fold models & dataset references promptly so weights don't accumulate in RAM.
        del fits, fold_art
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tmp_ckpt = fold_ckpt.with_name(fold_ckpt.name + f".tmp{os.getpid()}.npy")
        np.save(tmp_ckpt, preds)
        tmp_ckpt.replace(fold_ckpt)
        print(
            f"vote_fold_done slot={slot} fold={fold_pos}/{len(folds)} "
            f"id={fold.id} n_test={len(fold.test_idx)} pid={os.getpid()}",
            flush=True,
        )
        return preds

    if fold_worker:
        worker_done: list[int] = []
        while (fid := fold_queue.claim_next()) is not None:
            fold_pos, fold = folds_by_id[fid]
            try:
                _run_one_fold(fold_pos, fold)
                worker_done.append(fid)
            finally:
                fold_queue.release(fid)
        return {
            "slot": slot,
            "fold_worker": True,
            "completed_folds": worker_done,
            "ckpt_dir": str(ckpt_dir),
        }

    if gpus is not None and len(gpus) > 1 and len(fold_queue.pending_ids()) > 1:
        worker_cmd = [
            sys.executable,
            "-m",
            "qt.models.votes.job",
            "--slot",
            slot,
            "--fit",
            "--fold-worker",
            "--panel-dir",
            str(resolved_panel_dir),
            "--ckpt-dir",
            str(ckpt_dir),
        ]
        if allow_short_history:
            worker_cmd.append("--allow-short-history")
        if skip_resource_check:
            worker_cmd.append("--skip-resource-check")
        if llm_version_override is not None:
            worker_cmd.extend(["--llm-version", str(int(llm_version_override))])
        print(
            f"vote_dual_gpu_dispatch slot={slot} gpus={list(gpus)} "
            f"pending_folds={len(fold_queue.pending_ids())} ckpt_dir={ckpt_dir}",
            flush=True,
        )
        worker_results = run_worker_processes([(worker_cmd, int(g)) for g in gpus])
        for res in worker_results:
            for line in str(res.get("stdout", "")).splitlines():
                if line.strip():
                    print(f"[gpu{res['gpu']}] {line}", flush=True)

    for fold_pos, fold in enumerate(folds, 1):
        if fold_queue.skip_path(fold.id).exists():
            continue
        fold_ckpt = fold_queue.done_path(fold.id)
        preds: np.ndarray | None = None
        if fold_ckpt.exists():
            loaded = np.load(fold_ckpt)
            if loaded.shape == (len(fold.test_idx), 3) and np.all(np.isfinite(loaded)):
                preds = loaded
                print(
                    f"vote_fold_resumed slot={slot} fold={fold_pos}/{len(folds)} "
                    f"id={fold.id} n_test={len(fold.test_idx)}",
                    flush=True,
                )
        if preds is None:
            preds = _run_one_fold(fold_pos, fold)
            if preds is None:
                continue
        used_folds.append(fold)
        fold_preds.append(preds)
        for row_idx, prob_row in zip(fold.test_idx, preds, strict=True):
            ri = int(row_idx)
            oof_rows.append(
                (
                    fold.id,
                    targets.asofs[ri],
                    targets.markets[ri],
                    float(prob_row[0]),
                    float(prob_row[1]),
                    float(prob_row[2]),
                )
            )

    if not used_folds:
        raise RuntimeError(f"all {len(folds)} folds were skipped for vote slot {slot!r}")

    oof_probs = build_oof(used_folds, fold_preds, len(targets), targets.decision, val_cfg)
    metrics = evaluate_oof_votes(oof_probs, targets.y, targets.markets)
    metrics["n_folds"] = len(used_folds)
    metrics["n_folds_skipped"] = len(folds) - len(used_folds)
    metrics["device"] = plan.device
    log.info("vote_slot_oof", extra={"slot": slot, "model": model_name, **metrics})

    ver_row = conn.execute(
        "SELECT max(version) FROM model_registry WHERE name = %s", (model_name,)
    ).fetchone()
    version = 1 + (int(ver_row[0]) if ver_row is not None and ver_row[0] is not None else 0)

    # Final live ensemble fit strictly on pre-holdout rows whose labels are ALSO known pre-holdout.
    pre_holdout_idx = np.flatnonzero(
        ~in_holdout(targets.decision, val_cfg.holdout)
        & ~in_holdout(targets.known, val_cfg.holdout)
    )
    final_inner = inner_split(
        targets.decision,
        targets.known,
        pre_holdout_idx,
        ms.val_frac,
        ms.cal_frac,
        val_cfg.holdout,
    )
    separate_cnn1 = slot == "cnn1" and bool(getattr(cfg, "separate_market_models", False))
    separate_cnn2 = slot == "cnn2" and bool(getattr(cfg, "separate_market_models", False))
    conf = {
        "slot": slot,
        "slot_cfg": cfg.model_dump(mode="json"),
        "trainer": ms.model_dump(mode="json"),
        "holdout_start": str(val_cfg.holdout.start),
    }

    if separate_cnn1:
        assert isinstance(cfg, VoteCnn1Cfg)
        market_fits: dict[str, tuple[_FoldArtifacts, list[FittedStreaming]]] = {}
        for m_idx, mkt in enumerate(MARKETS):
            mkt_inner = _filter_inner_by_market(final_inner, targets.markets, mkt)
            if len(mkt_inner.fit) == 0:
                raise RuntimeError(f"cnn1 separate_market_models has 0 fit rows for {mkt!r}")
            mkt_art = _prepare_cnn1_market_fold(
                cfg,
                panel,
                targets.day_indices,
                targets.markets,
                mkt_inner.fit,
                mkt,
                ms.dropout,
                aux,
            )
            mkt_seed_fits = _train_seeds(mkt_art, mkt_inner, base_seed=m_idx * ms.seeds)
            market_fits[mkt] = (mkt_art, mkt_seed_fits)

        # Register in model_registry FIRST (FK parent of model_votes); never auto-activate.
        out_dir = registry.register(conn, model_name, version, slot, conf, {}, metrics, root=root)
        n_oof = write_oof_votes(conn, model_name, version, oof_rows)

        market_row_perms: dict[str, bool] = {}
        market_n_rows: dict[str, int] = {}
        n_final_seeds = 0
        for mkt, (mkt_art, mkt_seed_fits) in market_fits.items():
            mkt_dir = out_dir / mkt
            for k, fit in enumerate(mkt_seed_fits):
                fit.save(mkt_dir / f"seed_{k}")
            n_final_seeds = len(mkt_seed_fits)
            market_n_rows[mkt] = int(mkt_art.meta_extra.get("n_rows", 0))
            if mkt_art.row_perm is not None:
                _atomic_save_npy(mkt_dir / "row_perm.npy", mkt_art.row_perm)
                market_row_perms[mkt] = True
            else:
                market_row_perms[mkt] = False
        del market_fits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        artifact_meta: dict[str, Any] = {
            "slot": slot,
            "model": model_name,
            "version": version,
            "n_seeds": n_final_seeds,
            "use_scaler": use_scaler,
            "micro_batch": micro_batch,
            "dropout": float(ms.dropout),
            "cfg": cfg.model_dump(mode="json"),
            "in_channels": 2,
            "window_days": cfg.window_days,
            "row_order": cfg.row_order,
            "row_mode": cfg.row_mode,
            "separate_market_models": True,
            "market_row_perms": market_row_perms,
            "market_n_rows": market_n_rows,
            "scaler_mode": str(getattr(cfg, "scaler_mode", "pixel")),
            "warmup_frac": float(getattr(cfg, "warmup_frac", 0.0)),
            "class_weight_mode": str(getattr(cfg, "class_weight_mode", "none")),
            "directional_loss_weight": float(getattr(cfg, "directional_loss_weight", 0.0)),
        }
        _atomic_write_json(out_dir / "artifact_meta.json", artifact_meta)
    elif separate_cnn2:
        assert isinstance(cfg, VoteCnn2Cfg)
        cnn2_market_fits: dict[str, tuple[_FoldArtifacts, list[FittedStreaming]]] = {}
        for m_idx, mkt in enumerate(MARKETS):
            mkt_inner = _filter_inner_by_market(final_inner, targets.markets, mkt)
            if len(mkt_inner.fit) == 0:
                raise RuntimeError(f"cnn2 separate_market_models has 0 fit rows for {mkt!r}")
            mkt_art = _prepare_cnn2_market_fold(
                cfg,
                panel,
                targets.day_indices,
                targets.markets,
                mkt_inner.fit,
                mkt,
                ms.dropout,
                aux,
                targets_y=targets.y,
            )
            mkt_seed_fits = _train_seeds(mkt_art, mkt_inner, base_seed=m_idx * ms.seeds)
            cnn2_market_fits[mkt] = (mkt_art, mkt_seed_fits)

        out_dir = registry.register(conn, model_name, version, slot, conf, {}, metrics, root=root)
        n_oof = write_oof_votes(conn, model_name, version, oof_rows)

        market_ordered_assets: dict[str, list[dict[str, Any]]] = {}
        market_n_features: dict[str, int] = {}
        n_final_seeds = 0
        for mkt, (mkt_art, mkt_seed_fits) in cnn2_market_fits.items():
            mkt_dir = out_dir / mkt
            for k, fit in enumerate(mkt_seed_fits):
                fit.save(mkt_dir / f"seed_{k}")
            n_final_seeds = len(mkt_seed_fits)
            if mkt_art.cnn2_vocab is not None:
                mkt_art.cnn2_vocab.save(mkt_dir / "vocab.json")
            market_ordered_assets[mkt] = list(mkt_art.meta_extra["ordered_assets"])
            market_n_features[mkt] = int(mkt_art.meta_extra.get("n_features", 0))
        del cnn2_market_fits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        artifact_meta = {
            "slot": slot,
            "model": model_name,
            "version": version,
            "n_seeds": n_final_seeds,
            "use_scaler": use_scaler,
            "micro_batch": micro_batch,
            "dropout": float(ms.dropout),
            "cfg": cfg.model_dump(mode="json"),
            "in_channels": CNN2_NUM_CHANNELS,
            "window_days": cfg.window_days,
            "temporal_1d": bool(getattr(cfg, "temporal_1d", False)),
            "feature_mode": str(getattr(cfg, "feature_mode", "keywords")),
            "weight_lookback_days": int(getattr(cfg, "weight_lookback_days", 21)),
            "weight_power": float(getattr(cfg, "weight_power", 0.75)),
            "weight_clip_min": float(getattr(cfg, "weight_clip_min", 0.1)),
            "weight_clip_max": float(getattr(cfg, "weight_clip_max", 15.0)),
            "intensity_z_window": int(getattr(cfg, "intensity_z_window", 20)),
            "include_market_context": bool(getattr(cfg, "include_market_context", False)),
            "separate_market_models": True,
            "use_article_text_keywords": bool(getattr(cfg, "use_article_text_keywords", False)),
            "scaler_mode": str(getattr(cfg, "scaler_mode", "pixel")),
            "market_ordered_assets": market_ordered_assets,
            "market_n_features": market_n_features,
        }
        if llm_pin is not None:
            artifact_meta["llm_model"] = llm_pin[0]
            artifact_meta["llm_version"] = llm_pin[1]
        _atomic_write_json(out_dir / "artifact_meta.json", artifact_meta)
    else:
        final_art = _prepare_fold(
            slot,
            settings,
            panel,
            targets.day_indices,
            targets.markets,
            final_inner.fit,
            ms.dropout,
            aux,
            targets_y=targets.y,
        )
        final_fits = _train_seeds(final_art, final_inner, base_seed=0)

        # Register in model_registry FIRST (FK parent of model_votes); never auto-activate.
        out_dir = registry.register(conn, model_name, version, slot, conf, {}, metrics, root=root)
        n_oof = write_oof_votes(conn, model_name, version, oof_rows)

        for k, fit in enumerate(final_fits):
            fit.save(out_dir / f"seed_{k}")
        n_final_seeds = len(final_fits)
        del final_fits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if final_art.row_perm is not None:
            _atomic_save_npy(out_dir / "row_perm.npy", final_art.row_perm)
        if final_art.cnn2_vocab is not None:
            final_art.cnn2_vocab.save(out_dir / "vocab.json")
        if final_art.transformer_vocab is not None:
            _atomic_write_json(out_dir / "keyword_vocab.json", final_art.transformer_vocab)

        artifact_meta = {
            "slot": slot,
            "model": model_name,
            "version": version,
            "n_seeds": n_final_seeds,
            "use_scaler": use_scaler,
            "micro_batch": micro_batch,
            "dropout": float(ms.dropout),
            "cfg": cfg.model_dump(mode="json"),
            **final_art.meta_extra,
        }
        if llm_pin is not None:
            artifact_meta["llm_model"] = llm_pin[0]
            artifact_meta["llm_version"] = llm_pin[1]
        _atomic_write_json(out_dir / "artifact_meta.json", artifact_meta)

    if hasattr(conn, "commit"):
        conn.commit()

    return {
        "slot": slot,
        "model": model_name,
        "version": version,
        "n_oof": n_oof,
        "n_folds": len(folds),
        "metrics": metrics,
        "model_dir": str(out_dir),
    }


# ---------------------------------------------------------------- live scoring
def _build_model_from_meta(slot: str, meta: dict[str, Any]) -> nn.Module:
    """Reconstruct a vote model architecture from ``artifact_meta.json``."""
    raw_cfg = dict(meta["cfg"])
    if slot in ("mlp", "polymarket"):
        raw_cfg.setdefault("separate_market_heads", bool(meta.get("separate_market_heads", False)))
        raw_cfg.setdefault("input_mode", str(meta.get("input_mode", "full")))
    if slot == "transformer":
        raw_cfg.setdefault("separate_market_heads", bool(meta.get("separate_market_heads", False)))
    if slot == "mlp":
        return VoteMlp(int(meta["in_dim"]), VoteMlpCfg.model_validate(raw_cfg), dropout=0.0)
    if slot == "cnn1":
        n_rows_val = meta.get("n_rows")
        return VoteCnn1(
            int(meta["in_channels"]),
            VoteCnn1Cfg.model_validate(raw_cfg),
            dropout=0.0,
            n_rows=None if n_rows_val is None else int(n_rows_val),
        )
    if slot == "polymarket":
        return VotePolymarket(
            int(meta["in_dim"]),
            VotePolymarketCfg.model_validate(raw_cfg),
            dropout=0.0,
            poly_dim=meta.get("poly_dim"),
        )
    if slot == "transformer":
        return VoteTransformer(
            n_num_features=int(meta["n_num_features"]),
            vocab_size=int(meta["vocab_size"]),
            n_events=int(meta["n_events"]),
            n_sentiment_bins=int(meta["n_sentiment_bins"]),
            cfg=VoteTransformerCfg.model_validate(raw_cfg),
            dropout=0.0,
        )
    if slot == "cnn2":
        n_feat_val = meta.get("n_features")
        return VoteCnn2(
            in_channels=int(meta["in_channels"]),
            cfg=VoteCnn2Cfg.model_validate(raw_cfg),
            dropout=0.0,
            include_market_flag=not bool(meta.get("separate_market_models", False)),
            n_features=None if n_feat_val is None else int(n_feat_val),
        )
    raise ValueError(f"unsupported vote slot {slot!r}")


def _load_ensemble(model_path: Path, slot: str, meta: dict[str, Any]) -> list[FittedStreaming]:
    """Load saved seed weights, scalers, and calibration temperatures onto CPU."""
    n_seeds = int(meta["n_seeds"])
    use_scaler = bool(meta.get("use_scaler", slot != "cnn1"))
    fits: list[FittedStreaming] = []
    for k in range(n_seeds):
        seed_dir = model_path / f"seed_{k}"
        net = _build_model_from_meta(slot, meta)
        state = torch.load(seed_dir / "weights.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        net.eval()
        scaler_path = seed_dir / "scaler.npz"
        scaler = (
            StreamingScaler.load(scaler_path) if (use_scaler and scaler_path.exists()) else None
        )
        cal = json.loads((seed_dir / "calibration.json").read_text(encoding="utf-8"))
        fits.append(
            FittedStreaming(
                model=net,
                scaler=scaler,
                device="cpu",
                temperature=float(cal.get("temperature", 1.0)),
                best_epoch=int(cal.get("best_epoch", -1)),
            )
        )
    return fits


def score_slot(
    conn: psycopg.Connection,
    settings: Settings,
    slot: str,
    model_name: str,
    version: int,
    run_id: str,
    asof: datetime,
    *,
    root: Path | None = None,
    panel_dir: Path | None = None,
    panel: VotePanel | None = None,
) -> int:
    """Score both ``equity`` and ``crypto`` markets at ``asof`` and write ``kind='live'`` votes."""
    model_name_for_slot(slot)  # validate slot
    model_path = registry.model_dir(model_name, version, root)
    meta = json.loads((model_path / "artifact_meta.json").read_text(encoding="utf-8"))

    resolved_panel_dir = resolve_panel_dir(settings, panel_dir)
    if panel is None:
        if (resolved_panel_dir / "meta.json").exists():
            disk_panel = open_vote_panel(resolved_panel_dir)
            if panel_is_fresh_for(disk_panel, asof):
                panel = disk_panel
            else:
                log.info(
                    "vote_panel_disk_stale_falling_back_to_db",
                    extra={"slot": slot, "asof": asof.isoformat()},
                )
                panel = build_live_vote_panel_from_db(
                    conn, settings, asof, reference_dir=resolved_panel_dir
                )
        else:
            panel = build_live_vote_panel_from_db(
                conn, settings, asof, reference_dir=resolved_panel_dir
            )

    day_idx = panel.day_index(asof)
    if day_idx < 0:
        raise RuntimeError(f"vote panel has no data <= {asof.isoformat()} for slot {slot!r}")

    day_indices = np.array([day_idx, day_idx], dtype=np.int64)
    markets = list(MARKETS)
    window_days = int(meta["window_days"])

    dataset: StreamingDataset
    if slot == "mlp":
        dataset = MlpVoteDataset(
            panel,
            day_indices,
            markets,
            window_days=window_days,
            input_mode=str(meta.get("input_mode", "full")),
            return_dict=bool(meta.get("separate_market_heads", False)),
        )
    elif slot == "cnn1":
        if meta.get("separate_market_models"):
            probs_by_market: dict[str, tuple[float, float, float]] = {}
            mkt_perms = meta.get("market_row_perms") or {}
            cs_tables = (
                build_market_cross_section_tables(panel)
                if str(meta.get("row_mode", "full")) == "cross_section"
                else None
            )
            for mkt in markets:
                mkt_dir = model_path / mkt
                row_perm = (
                    np.load(mkt_dir / "row_perm.npy") if mkt_perms.get(mkt) else None
                )
                mkt_ds = Cnn1VoteDataset(
                    panel,
                    np.array([day_idx], dtype=np.int64),
                    [mkt],
                    window_days=window_days,
                    row_order=str(meta.get("row_order", "family")),
                    custom_row_perm=row_perm,
                    return_dict=bool(meta.get("use_scaler", True)),
                    row_mode=str(meta.get("row_mode", "full")),
                    cs_tables=cs_tables,
                    include_market_flag=False,
                )
                mkt_meta = dict(meta)
                mkt_meta["n_rows"] = (meta.get("market_n_rows") or {}).get(mkt, mkt_ds.n_rows)
                mkt_fits = _load_ensemble(mkt_dir, slot, mkt_meta)
                mkt_probs = predict_streaming_ensemble(
                    mkt_fits,
                    mkt_ds,
                    np.array([0], dtype=np.int64),
                    batch_size=1,
                )
                probs_by_market[mkt] = (
                    float(mkt_probs[0, 0]),
                    float(mkt_probs[0, 1]),
                    float(mkt_probs[0, 2]),
                )
            return write_live_votes(conn, run_id, asof, model_name, version, probs_by_market)
        row_perm = (
            np.load(model_path / "row_perm.npy") if meta.get("has_row_perm") else None
        )
        dataset = Cnn1VoteDataset(
            panel,
            day_indices,
            markets,
            window_days=window_days,
            row_order=str(meta.get("row_order", "family")),
            custom_row_perm=row_perm,
            return_dict=bool(meta.get("use_scaler", True)),
            row_mode=str(meta.get("row_mode", "full")),
        )
    elif slot == "polymarket":
        buckets = list(meta["buckets"])
        # Bound live Polymarket query to warmup for dp_20d + equity-session window_days (<= asof).
        start_idx = max(0, day_idx - (2 * window_days + 25))
        poly_features, _ = _load_polymarket_matrix(
            conn, panel, buckets, start_idx=start_idx, end_idx=day_idx
        )
        dataset = PolymarketVoteDataset(
            panel,
            poly_features,
            day_indices,
            markets,
            window_days=window_days,
            input_mode=str(meta.get("input_mode", "full")),
            return_dict=bool(meta.get("separate_market_heads", False)),
        )
    elif slot == "transformer":
        kw_to_id = json.loads((model_path / "keyword_vocab.json").read_text(encoding="utf-8"))
        llm_model = meta.get("llm_model")
        llm_version = meta.get("llm_version")
        if llm_model is None or llm_version is None:
            resolved = _resolve_llm_model_version(conn)
            if resolved is not None:
                llm_model, llm_version = resolved
        min_idx = max(0, day_idx - 4)
        min_asof = pd.Timestamp(panel.dates[min_idx]).tz_localize("UTC").to_pydatetime()
        raw_digests = _load_raw_digests(
            conn,
            panel,
            llm_model=llm_model,
            llm_version=llm_version,
            min_asof=min_asof,
            max_asof=asof,
        )
        day_digests = _build_transformer_day_digests(
            raw_digests, kw_to_id, meta["events"], int(meta["n_sentiment_bins"])
        )
        eq_sessions = panel.equity_session_indices()
        equity_day_digests = (
            _build_transformer_day_digests(
                raw_digests,
                kw_to_id,
                meta["events"],
                int(meta["n_sentiment_bins"]),
                roll_to_sessions=eq_sessions,
            )
            if len(eq_sessions) < panel.n_days
            else day_digests
        )
        dataset = TransformerVoteDataset(
            panel,
            day_digests,
            day_indices,
            markets,
            window_days=window_days,
            equity_day_digests=equity_day_digests,
            max_digest_tokens=meta.get("max_digest_tokens"),
            digest_len_bucket=int(meta.get("digest_len_bucket", 1)),
        )
    elif slot == "cnn2":
        llm_model = meta.get("llm_model")
        llm_version = meta.get("llm_version")
        if llm_model is None or llm_version is None:
            resolved = _resolve_llm_model_version(conn)
            if resolved is not None:
                llm_model, llm_version = resolved
        temporal_1d = bool(meta.get("temporal_1d", False))
        feature_mode = str(meta.get("feature_mode", "keywords"))
        include_ctx = bool(meta.get("include_market_context", False))
        z_win = int(meta.get("intensity_z_window", 20))
        w_lb = int(meta.get("weight_lookback_days", 21))
        if feature_mode == "structured_events":
            lookback_pad = 2 * (window_days + z_win) + 10
        elif temporal_1d:
            lookback_pad = 2 * window_days + 5
        else:
            lookback_pad = window_days
        min_idx = max(0, day_idx - lookback_pad)
        min_asof = pd.Timestamp(panel.dates[min_idx]).tz_localize("UTC").to_pydatetime()
        use_text_kw = bool(meta.get("use_article_text_keywords", False))
        log1p_ch = str(meta.get("scaler_mode", "pixel")) == "per_channel_log1p"
        raw_digests = _load_raw_digests(
            conn,
            panel,
            llm_model=llm_model,
            llm_version=llm_version,
            min_asof=min_asof,
            max_asof=asof,
            use_article_text_keywords=use_text_kw,
            extract_8k_items=(feature_mode == "structured_events"),
        )
        asset_weights_by_market = (
            load_pit_asset_weights(
                conn,
                panel,
                lookback_days=w_lb,
                power=float(meta.get("weight_power", 0.75)),
                clip_min=float(meta.get("weight_clip_min", 0.1)),
                clip_max=float(meta.get("weight_clip_max", 15.0)),
                start_idx=max(0, day_idx - (2 * window_days + w_lb + 20)),
                end_idx=day_idx,
            )
            if feature_mode == "structured_events"
            else {}
        )
        if meta.get("separate_market_models"):
            probs_by_market = {}
            mkt_assets_map = meta.get("market_ordered_assets") or {}
            mkt_n_feat_map = meta.get("market_n_features") or {}
            for mkt in markets:
                mkt_dir = model_path / mkt
                ordered_assets = [
                    AssetMeta(
                        asset_id=int(a["asset_id"]),
                        ticker=str(a["ticker"]),
                        asset_class=str(a["asset_class"]),
                        gics_sector=a.get("gics_sector"),
                    )
                    for a in mkt_assets_map[mkt]
                ]
                records_by_day = _digests_to_cnn2_records(
                    raw_digests, _ticker_to_asset_id(ordered_assets)
                )
                if feature_mode == "structured_events":
                    aw, mc = asset_weights_by_market.get(mkt, (None, None))
                    mkt_ds: StreamingDataset = Cnn2StructuredEventDataset(
                        ordered_assets=ordered_assets,
                        records_by_day=records_by_day,
                        day_indices=np.array([day_idx], dtype=np.int64),
                        markets=[mkt],
                        window_days=window_days,
                        panel=panel,
                        asset_weights=aw,
                        is_megacap=mc,
                        market=mkt,
                        include_market_context=include_ctx,
                        intensity_z_window=z_win,
                    )
                elif temporal_1d:
                    vocab = ClosedKeywordVocab.load(mkt_dir / "vocab.json")
                    mkt_ds = Cnn2Temporal1dDataset(
                        vocab=vocab,
                        ordered_assets=ordered_assets,
                        records_by_day=records_by_day,
                        day_indices=np.array([day_idx], dtype=np.int64),
                        markets=[mkt],
                        window_days=window_days,
                        panel=panel,
                        include_market_context=include_ctx,
                        market=mkt,
                    )
                else:
                    vocab = ClosedKeywordVocab.load(mkt_dir / "vocab.json")
                    mkt_ds = Cnn2VoteDataset(
                        vocab=vocab,
                        ordered_assets=ordered_assets,
                        records_by_day=records_by_day,
                        day_indices=np.array([day_idx], dtype=np.int64),
                        markets=[mkt],
                        window_days=window_days,
                        log1p_count_channels=log1p_ch,
                    )
                mkt_meta = dict(meta)
                if temporal_1d or feature_mode == "structured_events":
                    mkt_meta["n_features"] = mkt_n_feat_map.get(mkt, mkt_ds.n_features)
                mkt_fits = _load_ensemble(mkt_dir, slot, mkt_meta)
                mkt_probs = predict_streaming_ensemble(
                    mkt_fits,
                    mkt_ds,
                    np.array([0], dtype=np.int64),
                    batch_size=1,
                )
                probs_by_market[mkt] = (
                    float(mkt_probs[0, 0]),
                    float(mkt_probs[0, 1]),
                    float(mkt_probs[0, 2]),
                )
            return write_live_votes(conn, run_id, asof, model_name, version, probs_by_market)

        vocab = ClosedKeywordVocab.load(model_path / "vocab.json")
        ordered_assets = [
            AssetMeta(
                asset_id=int(a["asset_id"]),
                ticker=str(a["ticker"]),
                asset_class=str(a["asset_class"]),
                gics_sector=a.get("gics_sector"),
            )
            for a in meta["ordered_assets"]
        ]
        records_by_day = _digests_to_cnn2_records(raw_digests, _ticker_to_asset_id(ordered_assets))
        dataset = Cnn2VoteDataset(
            vocab=vocab,
            ordered_assets=ordered_assets,
            records_by_day=records_by_day,
            day_indices=day_indices,
            markets=markets,
            window_days=window_days,
            log1p_count_channels=log1p_ch,
        )
    else:
        raise ValueError(f"unsupported vote slot {slot!r}")

    fits = _load_ensemble(model_path, slot, meta)
    probs = predict_streaming_ensemble(
        fits,
        dataset,
        np.array([0, 1], dtype=np.int64),
        batch_size=max(2, int(meta.get("micro_batch", 2))),
    )
    probs_by_market = {
        mkt: (float(probs[i, 0]), float(probs[i, 1]), float(probs[i, 2]))
        for i, mkt in enumerate(markets)
    }
    return write_live_votes(conn, run_id, asof, model_name, version, probs_by_market)


# ---------------------------------------------------------------- live runner registration
def _make_runner(slot: str) -> VoteRunner:
    def _runner(
        conn: psycopg.Connection,
        settings: Settings,
        model_name: str,
        version: int,
        run_id: str,
        asof: datetime,
        *,
        panel: VotePanel | None = None,
    ) -> int:
        return score_slot(conn, settings, slot, model_name, version, run_id, asof, panel=panel)

    _runner.__name__ = f"score_{slot}_runner"
    return _runner


def register_all_vote_runners() -> None:
    """Register live runners for all 5 Phase 9 vote slots with ``qt.models.votes``."""
    for slot in SUPPORTED_SLOTS:
        register_vote_runner(slot, _make_runner(slot))


register_all_vote_runners()


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m qt.models.votes.job")
    ap.add_argument(
        "--slot",
        choices=SUPPORTED_SLOTS,
        help="vote model slot to fit or score",
    )
    ap.add_argument(
        "--build-panel",
        action="store_true",
        help="export the shared memmap vote feature panel from Postgres",
    )
    ap.add_argument(
        "--fit",
        action="store_true",
        help="run walk-forward OOF training and register artifacts (never activates)",
    )
    ap.add_argument(
        "--score",
        action="store_true",
        help="score live equity + crypto votes for --asof",
    )
    ap.add_argument(
        "--allow-short-history",
        action="store_true",
        help="bypass min_months / min_news_months history gates (for smoke tests only)",
    )
    ap.add_argument(
        "--panel-dir",
        type=Path,
        default=None,
        help="override vote feature panel directory",
    )
    ap.add_argument(
        "--asof",
        type=datetime.fromisoformat,
        default=None,
        help="ISO timestamp for --score (default: now UTC)",
    )
    ap.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="run_id for --score (default: generated UTC id)",
    )
    ap.add_argument(
        "--version",
        type=int,
        default=None,
        help="registered model version for --score (default: latest registered)",
    )
    ap.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="comma-separated GPU indices for multi-GPU fold workers (e.g. 0,1)",
    )
    ap.add_argument(
        "--fold-worker",
        action="store_true",
        help="internal worker mode: claim & run folds from --ckpt-dir then exit",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="override fold checkpoint directory (used by --fold-worker)",
    )
    ap.add_argument(
        "--skip-resource-check",
        action="store_true",
        help="skip blackout/RAM pre-check (used by spawned fold workers)",
    )
    ap.add_argument(
        "--llm-version",
        type=int,
        default=None,
        help="override llm_news version for transformer/cnn2 article_digest lookup",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn

    ap = build_parser()
    args = ap.parse_args(argv)
    if not (args.build_panel or args.fit or args.score):
        ap.error("nothing to do: pass --build-panel, --fit, and/or --score")
    if (args.fit or args.score) and not args.slot:
        ap.error("--slot is required when using --fit or --score")

    settings = config.load()
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)

    resolved_panel = resolve_panel_dir(settings, args.panel_dir)
    with connect() as conn:
        if args.build_panel:
            build_vote_panel_from_db(conn, settings, resolved_panel)
            log.info("vote_panel_built", extra={"panel_dir": str(resolved_panel)})

        if args.fit:
            summary = fit_slot(
                conn,
                settings,
                args.slot,
                panel_dir=resolved_panel,
                allow_short_history=args.allow_short_history,
                skip_resource_check=bool(args.skip_resource_check),
                gpus=parse_gpu_list(args.gpus),
                fold_worker=bool(args.fold_worker),
                ckpt_dir_override=args.ckpt_dir,
                llm_version_override=args.llm_version,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, default=str))

        if args.score:
            mname = model_name_for_slot(args.slot)
            version = args.version
            if version is None:
                row = conn.execute(
                    "SELECT max(version) FROM model_registry WHERE name = %s", (mname,)
                ).fetchone()
                if row is None or row[0] is None:
                    raise RuntimeError(f"no registered version found for {mname}")
                version = int(row[0])
            now = datetime.now(UTC)
            asof = args.asof.replace(tzinfo=args.asof.tzinfo or UTC) if args.asof else now
            run_id = args.run_id or f"vote_{args.slot}_{now.strftime('%Y%m%dT%H%M%SZ')}"
            n_written = score_slot(
                conn,
                settings,
                args.slot,
                mname,
                version,
                run_id,
                asof,
                panel_dir=resolved_panel,
            )
            conn.commit()
            print(
                json.dumps(
                    {
                        "slot": args.slot,
                        "model": mname,
                        "version": version,
                        "run_id": run_id,
                        "asof": asof.isoformat(),
                        "rows_written": n_written,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
