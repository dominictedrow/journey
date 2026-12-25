"""Read-only Point-in-Time (PIT) bridge into portfolio_manager's ``public.*`` tables.

Every query enforces strict ``<= candle_close_utc`` filtering across both event
release timestamps (``released_at`` / ``asof``) and downstream model/LLM scoring
timestamps (``scored_at``) so future annotations never leak backward.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from psycopg import sql

from dt.common.config import load_settings

_RESERVED_NUMERIC_SLOTS = 4


def _require_utc(ts: datetime, label: str = "candle_close_utc") -> datetime:
    if ts.tzinfo is None:
        raise ValueError(f"{label} must be timezone-aware (UTC); got naive datetime {ts!r}")
    return ts.astimezone(UTC)


def _table(schema: str, name: str) -> sql.Composed:
    return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(name))


def encode_news_digest_embedding(
    *,
    keywords: Sequence[str],
    sentiment: float,
    event_type: str,
    p_relevant: float,
    tickers: Sequence[str],
    dim: int = 64,
) -> np.ndarray:
    """Deterministically hash/project a news digest into a ``float32`` vector of length ``dim``.

    Uses keyed BLAKE2b signed feature hashing (deterministic across Python processes and OSes)
    for categorical/text tokens and preserves exact scalar slots for sentiment, relevance,
    ticker count, and keyword count in the leading four coordinates.
    """
    if dim < _RESERVED_NUMERIC_SLOTS + 4:
        raise ValueError(f"news_emb_dim must be >= {_RESERVED_NUMERIC_SLOTS + 4}, got {dim}")

    vec = np.zeros(dim, dtype=np.float32)
    vec[0] = float(np.clip(sentiment, -1.0, 1.0))
    vec[1] = float(np.clip(p_relevant, 0.0, 1.0))
    vec[2] = float(math.log1p(len(tickers)))
    vec[3] = float(math.log1p(len(keywords)))

    proj_dim = dim - _RESERVED_NUMERIC_SLOTS
    tokens: list[tuple[str, float]] = [(f"evt:{event_type.lower().strip()}", 1.5)]
    for kw in keywords:
        tok = kw.lower().strip()
        if tok:
            tokens.append((f"kw:{tok}", 1.0))
    for tk in tickers:
        tok = tk.upper().strip()
        if tok:
            tokens.append((f"tk:{tok}", 0.75))

    if tokens:
        hash_part = np.zeros(proj_dim, dtype=np.float64)
        for token, weight in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            idx1 = int.from_bytes(digest[0:4], "little") % proj_dim
            sign1 = 1.0 if (digest[4] & 1) == 0 else -1.0
            idx2 = int.from_bytes(digest[5:9], "little") % proj_dim
            sign2 = 1.0 if (digest[9] & 1) == 0 else -1.0
            hash_part[idx1] += sign1 * weight
            hash_part[idx2] += sign2 * (0.5 * weight)
        norm = float(np.linalg.norm(hash_part))
        if norm > 0.0:
            hash_part /= norm
        vec[_RESERVED_NUMERIC_SLOTS:] = hash_part.astype(np.float32)
    return vec


def fetch_regime_and_macro_pit(
    conn: Any,
    candle_close_utc: datetime,
    *,
    pm_schema: str = "public",
) -> dict[str, Any]:
    """Fetch latest PIT regime state and market-level macro features with ``asof <= T``."""
    t_utc = _require_utc(candle_close_utc)

    regime_query = sql.SQL(
        """
        SELECT asof, quadrant, hmm_calm, hmm_normal, hmm_stress, stress_score
        FROM {regime_tbl}
        WHERE asof <= %(t_utc)s
        ORDER BY asof DESC, regime_version DESC
        LIMIT 1
        """
    ).format(regime_tbl=_table(pm_schema, "regime"))

    features_query = sql.SQL(
        """
        SELECT DISTINCT ON (feature_name)
               feature_name, feature_version, asof, value
        FROM {features_tbl}
        WHERE asset_id IS NULL
          AND asof <= %(t_utc)s
        ORDER BY feature_name, asof DESC, feature_version DESC
        """
    ).format(features_tbl=_table(pm_schema, "features"))

    regime_out: dict[str, Any] = {
        "asof": None,
        "quadrant": None,
        "hmm_calm": None,
        "hmm_normal": None,
        "hmm_stress": None,
        "stress_score": None,
    }
    macro_features: dict[str, float | None] = {}
    macro_asof: dict[str, datetime] = {}

    with conn.cursor() as cur:
        cur.execute(regime_query, {"t_utc": t_utc})
        row = cur.fetchone()
        if row is not None:
            asof_val = _require_utc(row[0], "regime.asof")
            regime_out = {
                "asof": asof_val,
                "quadrant": row[1],
                "hmm_calm": float(row[2]) if row[2] is not None else None,
                "hmm_normal": float(row[3]) if row[3] is not None else None,
                "hmm_stress": float(row[4]) if row[4] is not None else None,
                "stress_score": float(row[5]) if row[5] is not None else None,
            }

        cur.execute(features_query, {"t_utc": t_utc})
        for fname, _fver, fasof, fval in cur.fetchall():
            macro_features[str(fname)] = float(fval) if fval is not None else None
            macro_asof[str(fname)] = _require_utc(fasof, "features.asof")

    return {
        "as_of_utc": t_utc,
        "regime": regime_out,
        "macro_features": macro_features,
        "macro_asof": macro_asof,
    }


def fetch_news_digests_pit(
    conn: Any,
    candle_close_utc: datetime,
    *,
    lookback_minutes: int = 60,
    news_emb_dim: int | None = None,
    max_events: int | None = None,
    pm_schema: str = "public",
) -> list[dict[str, Any]]:
    """Fetch strictly PIT news digests for CGCMA.

    Requires ALL THREE timestamps to satisfy ``<= candle_close_utc``:
    - ``a.released_at <= T``
    - ``r.scored_at   <= T``
    - ``d.scored_at   <= T``

    This prevents future SVM relevance or LLM digest latency from leaking backward.
    """
    t_utc = _require_utc(candle_close_utc)
    if lookback_minutes <= 0:
        raise ValueError("lookback_minutes must be positive")
    t_start = t_utc - timedelta(minutes=lookback_minutes)

    if news_emb_dim is None or max_events is None:
        cfg = load_settings().models.cgcma
        news_emb_dim = cfg.news_emb_dim if news_emb_dim is None else news_emb_dim
        max_events = cfg.max_events if max_events is None else max_events

    query = sql.SQL(
        """
        WITH latest_rel AS (
            SELECT DISTINCT ON (r.article_id)
                   r.article_id, r.p_relevant, r.scored_at
            FROM {rel_tbl} r
            WHERE r.scored_at <= %(t_utc)s
            ORDER BY r.article_id, r.scored_at DESC, r.version DESC
        ),
        latest_dig AS (
            SELECT DISTINCT ON (d.article_id)
                   d.article_id, d.tickers, d.keywords, d.sentiment, d.event_type, d.scored_at
            FROM {dig_tbl} d
            WHERE d.scored_at <= %(t_utc)s
            ORDER BY d.article_id, d.scored_at DESC, d.version DESC
        )
        SELECT a.article_id,
               a.released_at,
               r.scored_at AS rel_scored_at,
               d.scored_at AS dig_scored_at,
               r.p_relevant,
               d.sentiment,
               d.event_type,
               d.keywords,
               COALESCE(NULLIF(d.tickers, ARRAY[]::text[]), a.tickers) AS tickers
        FROM {art_tbl} a
        INNER JOIN latest_rel r ON r.article_id = a.article_id
        INNER JOIN latest_dig d ON d.article_id = a.article_id
        WHERE a.released_at <= %(t_utc)s
          AND a.released_at >= %(t_start)s
          AND r.scored_at <= %(t_utc)s
          AND d.scored_at <= %(t_utc)s
        ORDER BY GREATEST(a.released_at, d.scored_at) DESC
        LIMIT %(max_events)s
        """
    ).format(
        art_tbl=_table(pm_schema, "articles"),
        rel_tbl=_table(pm_schema, "article_relevance"),
        dig_tbl=_table(pm_schema, "article_digest"),
    )

    events: list[dict[str, Any]] = []
    with conn.cursor() as cur:
        cur.execute(query, {"t_utc": t_utc, "t_start": t_start, "max_events": int(max_events)})
        for row in cur.fetchall():
            (
                article_id,
                released_at,
                rel_scored_at,
                dig_scored_at,
                p_relevant,
                sentiment,
                event_type,
                keywords,
                tickers,
            ) = row
            rel_ts = _require_utc(released_at, "articles.released_at")
            r_sc_ts = _require_utc(rel_scored_at, "article_relevance.scored_at")
            d_sc_ts = _require_utc(dig_scored_at, "article_digest.scored_at")
            # Defensive belt-and-suspenders PIT guard in Python as well as SQL
            if rel_ts > t_utc or r_sc_ts > t_utc or d_sc_ts > t_utc:
                continue

            ready_ts = max(rel_ts, d_sc_ts)
            dt_sec = max(0.0, (t_utc - ready_ts).total_seconds())
            kw_list = list(keywords or [])
            tk_list = list(tickers or [])
            emb = encode_news_digest_embedding(
                keywords=kw_list,
                sentiment=float(sentiment),
                event_type=str(event_type),
                p_relevant=float(p_relevant),
                tickers=tk_list,
                dim=int(news_emb_dim),
            )
            events.append(
                {
                    "article_id": int(article_id),
                    "released_at": rel_ts,
                    "relevance_scored_at": r_sc_ts,
                    "digest_scored_at": d_sc_ts,
                    "dt_sec": dt_sec,
                    "p_relevant": float(p_relevant),
                    "sentiment": float(sentiment),
                    "event_type": str(event_type),
                    "keywords": kw_list,
                    "tickers": tk_list,
                    "embedding": emb,
                }
            )
    return events


def fetch_polymarket_pit(
    conn: Any,
    candle_close_utc: datetime,
    *,
    delta_minutes: int = 60,
    pm_schema: str = "public",
) -> dict[str, dict[str, float]]:
    """Fetch PIT Polymarket bucket-level probabilities and trailing 60m deltas."""
    t_utc = _require_utc(candle_close_utc)
    t_prev = t_utc - timedelta(minutes=delta_minutes)

    query = sql.SQL(
        """
        WITH latest_now AS (
            SELECT DISTINCT ON (t.yes_token_id)
                   t.yes_token_id, t.prob, t.volume, t.released_at
            FROM {ticks_tbl} t
            WHERE t.released_at <= %(t_utc)s
            ORDER BY t.yes_token_id, t.released_at DESC, t.ts DESC
        ),
        latest_prev AS (
            SELECT DISTINCT ON (t.yes_token_id)
                   t.yes_token_id, t.prob AS prev_prob
            FROM {ticks_tbl} t
            WHERE t.released_at <= %(t_prev)s
            ORDER BY t.yes_token_id, t.released_at DESC, t.ts DESC
        )
        SELECT m.bucket,
               n.prob,
               p.prev_prob,
               COALESCE(m.volume_usd, n.volume, 1.0) AS weight_usd
        FROM {mkt_tbl} m
        INNER JOIN latest_now n ON n.yes_token_id = m.yes_token_id
        LEFT JOIN latest_prev p ON p.yes_token_id = m.yes_token_id
        WHERE (m.created_at IS NULL OR m.created_at <= %(t_utc)s)
          AND (m.resolved_at IS NULL OR m.resolved_at > %(t_utc)s)
        """
    ).format(
        ticks_tbl=_table(pm_schema, "raw_polymarket_ticks"),
        mkt_tbl=_table(pm_schema, "polymarket_markets"),
    )

    bucket_rows: dict[str, list[tuple[float, float | None, float]]] = {}
    with conn.cursor() as cur:
        cur.execute(query, {"t_utc": t_utc, "t_prev": t_prev})
        for bucket, prob, prev_prob, weight in cur.fetchall():
            b = str(bucket)
            w = max(float(weight) if weight is not None else 1.0, 1e-6)
            p_now = float(prob)
            p_old = float(prev_prob) if prev_prob is not None else None
            bucket_rows.setdefault(b, []).append((p_now, p_old, w))

    summary: dict[str, dict[str, float]] = {}
    for bucket, entries in bucket_rows.items():
        probs = np.array([e[0] for e in entries], dtype=np.float64)
        weights = np.array([e[2] for e in entries], dtype=np.float64)
        deltas = [e[0] - e[1] for e in entries if e[1] is not None]
        w_prob = float(np.sum(probs * weights) / np.sum(weights))
        summary[bucket] = {
            "prob_mean": float(np.mean(probs)),
            "prob_vol_weighted": w_prob,
            "delta_60m": float(np.mean(deltas)) if deltas else 0.0,
            "market_count": float(len(entries)),
        }
    return summary


def fetch_sp500_priors_pit(
    conn: Any,
    candle_close_utc: datetime,
    *,
    pm_schema: str = "public",
) -> list[dict[str, Any]]:
    """Fetch survivorship-free PIT S&P 500 membership + PM daily conviction priors.

    Uses the latest ``public.index_membership`` snapshot with ``index_code = 'SPX'`` and
    ``released_at <= candle_close_utc``, joined with ``public.assets``, latest PIT
    ``public.meta_scores`` (``asof <= T``), and latest PIT ``public.predictions`` (``asof <= T``).
    """
    t_utc = _require_utc(candle_close_utc)

    query = sql.SQL(
        """
        WITH latest_snap AS (
            SELECT MAX(snapshot_at) AS snap_at
            FROM {mem_tbl}
            WHERE index_code = 'SPX'
              AND released_at <= %(t_utc)s
        ),
        members AS (
            SELECT DISTINCT ON (m.ticker)
                   m.ticker, m.asset_id, m.snapshot_at, m.released_at
            FROM {mem_tbl} m
            INNER JOIN latest_snap ls ON m.snapshot_at = ls.snap_at
            WHERE m.index_code = 'SPX'
              AND m.released_at <= %(t_utc)s
            ORDER BY m.ticker, m.released_at DESC
        ),
        latest_meta AS (
            SELECT DISTINCT ON (ms.asset_id)
                   ms.asset_id, ms.asof, ms.score, ms.conviction, ms.market_risk
            FROM {meta_tbl} ms
            WHERE ms.asof <= %(t_utc)s
            ORDER BY ms.asset_id, ms.asof DESC, ms.version DESC
        ),
        latest_pred AS (
            SELECT DISTINCT ON (pr.asset_id)
                   pr.asset_id, pr.asof, pr.p_up, pr.p_flat, pr.p_down
            FROM {pred_tbl} pr
            WHERE pr.asof <= %(t_utc)s
            ORDER BY pr.asset_id, pr.asof DESC, pr.created_at DESC
        )
        SELECT mem.ticker,
               COALESCE(mem.asset_id, a.asset_id) AS asset_id,
               a.cik,
               a.gics_sector,
               lm.score,
               lm.conviction,
               lm.market_risk,
               lp.p_up,
               lp.p_flat,
               lp.p_down
        FROM members mem
        LEFT JOIN {assets_tbl} a
               ON (mem.asset_id IS NOT NULL AND a.asset_id = mem.asset_id)
               OR (mem.asset_id IS NULL AND a.ticker = mem.ticker)
        LEFT JOIN latest_meta lm ON lm.asset_id = COALESCE(mem.asset_id, a.asset_id)
        LEFT JOIN latest_pred lp ON lp.asset_id = COALESCE(mem.asset_id, a.asset_id)
        ORDER BY mem.ticker ASC
        """
    ).format(
        mem_tbl=_table(pm_schema, "index_membership"),
        assets_tbl=_table(pm_schema, "assets"),
        meta_tbl=_table(pm_schema, "meta_scores"),
        pred_tbl=_table(pm_schema, "predictions"),
    )

    out: list[dict[str, Any]] = []
    with conn.cursor() as cur:
        cur.execute(query, {"t_utc": t_utc})
        for row in cur.fetchall():
            (
                ticker,
                asset_id,
                cik,
                gics_sector,
                score,
                conviction,
                market_risk,
                p_up,
                p_flat,
                p_down,
            ) = row
            out.append(
                {
                    "ticker": str(ticker),
                    "asset_id": int(asset_id) if asset_id is not None else None,
                    "cik": str(cik) if cik is not None else None,
                    "gics_sector": str(gics_sector) if gics_sector is not None else None,
                    "meta_score": float(score) if score is not None else 0.0,
                    "conviction": float(conviction) if conviction is not None else 0.0,
                    "market_risk": float(market_risk) if market_risk is not None else 0.0,
                    "p_up": float(p_up) if p_up is not None else 1.0 / 3.0,
                    "p_flat": float(p_flat) if p_flat is not None else 1.0 / 3.0,
                    "p_down": float(p_down) if p_down is not None else 1.0 / 3.0,
                }
            )
    return out
