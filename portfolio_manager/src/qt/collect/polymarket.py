"""Polymarket prediction-market collector (Phase 9d, docs/components/09_vote_models.md §6, D-083).

Fetches public Gamma markets (open + resolved) matching configured macro/policy buckets
(``elections``, ``fed_policy``, ``tariffs_trade``, ``fiscal_shutdown``) and their daily CLOB
probability histories into:

- ``polymarket_markets`` (metadata, upserted when an open market resolves)
- ``raw_polymarket_ticks`` (strictly append-only, ``released_at = ts`` in UTC)

Public endpoints only, no API key required (verified 2026-12-03, ``docs/plan/API_REGISTRY.md``).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from psycopg.types.json import Jsonb

from qt.collect.base import CollectResult, RunCtx, exceeds_failure_budget, insert_rows
from qt.collect.http import HttpError

log = logging.getLogger("qt.collect.polymarket")

TICK_COLS = ("yes_token_id", "ts", "prob", "volume", "released_at")
FLUSH_MARKETS = 50


def compile_buckets(buckets: dict[str, list[str]]) -> list[tuple[str, list[re.Pattern[str]]]]:
    """Compile bucket regex rules in config order (first matching bucket wins)."""
    return [(name, [re.compile(p, re.IGNORECASE) for p in pats]) for name, pats in buckets.items()]


def classify_bucket(
    question: str,
    slug: str,
    compiled: list[tuple[str, list[re.Pattern[str]]]],
) -> str | None:
    """Return the first matching macro bucket name for a market, or None if unmatched."""
    haystack = f"{question} {slug}".strip()
    for name, pats in compiled:
        if any(p.search(haystack) for p in pats):
            return name
    return None


def _parse_ts(val: Any) -> datetime | None:
    if not val:
        return None
    if isinstance(val, (int, float)):
        return datetime.fromtimestamp(float(val), tz=UTC)
    s = str(val).strip()
    if not s:
        return None
    # Gamma returns ISO-8601 strings with 'Z' or '+00:00' or space separator.
    s = s.replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _parse_json_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return []
    return []


def extract_yes_token_id(market: dict[str, Any]) -> str | None:
    """Extract the 'Yes' outcome CLOB token id from a Gamma market payload."""
    tokens = _parse_json_list(market.get("clobTokenIds"))
    if not tokens:
        return None
    outcomes = _parse_json_list(market.get("outcomes"))
    for idx, label in enumerate(outcomes):
        if label.strip().lower() == "yes" and idx < len(tokens):
            return tokens[idx]
    return tokens[0]


def parse_market(
    raw: dict[str, Any],
    compiled_buckets: list[tuple[str, list[re.Pattern[str]]]],
    min_volume_usd: float,
    history_start: datetime,
) -> dict[str, Any] | None:
    """Normalize a Gamma market payload into a row dict, or None if filtered out."""
    market_id = str(raw.get("id") or "").strip()
    question = str(raw.get("question") or "").strip()
    slug = str(raw.get("slug") or "").strip()
    if not market_id or not question:
        return None

    vol_raw = raw.get("volumeNum")
    if vol_raw is None:
        vol_raw = raw.get("volume")
    try:
        volume_usd = float(vol_raw) if vol_raw is not None else 0.0
    except (TypeError, ValueError):
        volume_usd = 0.0
    if volume_usd < min_volume_usd:
        return None

    bucket = classify_bucket(question, slug, compiled_buckets)
    if bucket is None:
        return None

    yes_token_id = extract_yes_token_id(raw)
    if not yes_token_id:
        return None

    created_at = _parse_ts(raw.get("createdAt")) or _parse_ts(raw.get("startDate"))
    end_date = _parse_ts(raw.get("endDate"))
    closed = bool(raw.get("closed"))
    resolved_at = _parse_ts(raw.get("closedTime")) if closed else None
    if closed and resolved_at is None:
        resolved_at = end_date

    # Skip ancient resolved markets that closed before our backfill floor.
    if closed and resolved_at is not None and resolved_at < history_start:
        return None

    meta = {
        "slug": slug,
        "closed": closed,
        "active": bool(raw.get("active")),
        "volume24hr": raw.get("volume24hr"),
        "outcomes": _parse_json_list(raw.get("outcomes")),
    }
    return {
        "market_id": market_id,
        "question": question,
        "bucket": bucket,
        "yes_token_id": yes_token_id,
        "created_at": created_at,
        "end_date": end_date,
        "resolved_at": resolved_at,
        "volume_usd": volume_usd,
        "metadata": meta,
    }


def parse_price_history(
    yes_token_id: str,
    payload: dict[str, Any],
    *,
    until: datetime,
    volume_usd: float | None = None,
) -> list[tuple[str, datetime, float, float | None, datetime]]:
    """Parse CLOB ``prices-history`` JSON into append-only tick tuples.

    Each tick carries ``released_at = ts`` (UTC). Ticks after ``until`` or outside ``[0, 1]``
    are dropped so no future or invalid observations ever enter the table.
    """
    hist = payload.get("data")
    if not isinstance(hist, list):
        hist = payload.get("history")
    if not isinstance(hist, list):
        return []
    out: list[tuple[str, datetime, float, float | None, datetime]] = []
    for pt in hist:
        if not isinstance(pt, dict):
            continue
        raw_t = pt.get("timestamp", pt.get("t"))
        raw_p = pt.get("price", pt.get("p"))
        if raw_t is None or raw_p is None:
            continue
        try:
            ts = datetime.fromtimestamp(int(raw_t), tz=UTC)
            prob = float(raw_p)
        except (TypeError, ValueError, OSError):
            continue
        if ts > until:
            continue
        if not (0.0 <= prob <= 1.0):
            continue
        out.append((yes_token_id, ts, prob, volume_usd, ts))
    return out


def upsert_markets(conn: Any, markets: list[dict[str, Any]]) -> int:
    """Upsert matched Polymarket metadata rows without touching historical ticks."""
    if not markets:
        return 0
    sql_stmt = """
        INSERT INTO polymarket_markets
            (market_id, question, bucket, yes_token_id, created_at, end_date, resolved_at,
             volume_usd, metadata)
        VALUES (%(market_id)s, %(question)s, %(bucket)s, %(yes_token_id)s, %(created_at)s,
                %(end_date)s, %(resolved_at)s, %(volume_usd)s, %(metadata)s)
        ON CONFLICT (market_id) DO UPDATE SET
            question    = EXCLUDED.question,
            bucket      = EXCLUDED.bucket,
            created_at  = COALESCE(polymarket_markets.created_at, EXCLUDED.created_at),
            end_date    = COALESCE(EXCLUDED.end_date, polymarket_markets.end_date),
            resolved_at = COALESCE(EXCLUDED.resolved_at, polymarket_markets.resolved_at),
            volume_usd  = COALESCE(EXCLUDED.volume_usd, polymarket_markets.volume_usd),
            metadata    = CASE
                WHEN polymarket_markets.metadata @> '{"clob_gone": true}'::jsonb
                THEN EXCLUDED.metadata || '{"clob_gone": true}'::jsonb
                ELSE EXCLUDED.metadata
            END,
            updated_at  = now()
    """
    with conn.cursor() as cur:
        for m in markets:
            params = dict(m)
            params["metadata"] = Jsonb(m["metadata"])
            cur.execute(sql_stmt, params)
    return len(markets)


def mark_markets_gone(conn: Any, market_ids: list[str]) -> int:
    """Persist ``clob_gone=true`` on closed markets whose CLOB history returned HTTP 410 Gone."""
    if not market_ids:
        return 0
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE polymarket_markets
            SET metadata = COALESCE(metadata, '{}'::jsonb) || '{"clob_gone": true}'::jsonb,
                updated_at = now()
            WHERE market_id = ANY(%s)
            """,
            (market_ids,),
        )
        return cur.rowcount or 0


class PolymarketCollector:
    """Collect curated Polymarket macro markets + daily CLOB probability history."""

    name = "polymarket"
    required_secrets: tuple[str, ...] = ()

    def collect(
        self, ctx: RunCtx, *, since: datetime | None, until: datetime
    ) -> CollectResult:
        cfg = ctx.settings.config.collect.polymarket
        compiled = compile_buckets(cfg.buckets)
        history_start = _parse_ts(cfg.history_start) or datetime(2024, 1, 1, tzinfo=UTC)
        res = CollectResult()

        # Already-synced token ids from raw_polymarket_ticks (avoids unbounded cursor JSONB),
        # plus closed markets previously retired by CLOB (HTTP 410 Gone).
        synced_tokens = {
            r[0]
            for r in ctx.conn.execute(
                "SELECT DISTINCT yes_token_id FROM raw_polymarket_ticks"
            ).fetchall()
        }
        gone_tokens = {
            r[0]
            for r in ctx.conn.execute(
                "SELECT yes_token_id FROM polymarket_markets "
                "WHERE metadata @> '{\"clob_gone\": true}'::jsonb"
            ).fetchall()
        }

        matched: dict[str, dict[str, Any]] = {}
        for closed_flag, max_pages in (
            ("false", cfg.max_pages_open),
            ("true", cfg.max_pages_closed),
        ):
            for page in range(max_pages):
                params = {
                    "closed": closed_flag,
                    "limit": cfg.page_limit,
                    "offset": page * cfg.page_limit,
                    "order": "volumeNum",
                    "ascending": "false",
                }
                try:
                    batch = ctx.http.get(cfg.gamma_url, params=params).json()
                except HttpError as exc:
                    if exc.status == 422:
                        break  # Gamma pagination offset ceiling reached
                    raise
                if not isinstance(batch, list) or not batch:
                    break
                for raw in batch:
                    if not isinstance(raw, dict):
                        continue
                    parsed = parse_market(raw, compiled, cfg.min_volume_usd, history_start)
                    if parsed is not None:
                        matched[parsed["market_id"]] = parsed
                # Since Gamma returns descending by volumeNum, stop early once below floor.
                last_vol = batch[-1].get("volumeNum") if isinstance(batch[-1], dict) else None
                try:
                    if last_vol is not None and float(last_vol) < cfg.min_volume_usd:
                        break
                except (TypeError, ValueError):
                    pass
                if len(batch) < cfg.page_limit:
                    break

        markets_list = list(matched.values())
        n_markets = upsert_markets(ctx.conn, markets_list)
        ctx.conn.commit()
        res.rows["polymarket_markets"] = n_markets
        res.rows.setdefault("raw_polymarket_ticks", 0)

        # Fetch daily CLOB probability history for every open market and any unsynced closed market.
        tick_rows: list[tuple[str, datetime, float, float | None, datetime]] = []
        gone_market_ids: list[str] = []
        markets_in_batch = 0
        clob_attempted = 0
        clob_failed: dict[str, str] = {}

        def _flush_ticks() -> None:
            nonlocal markets_in_batch
            if tick_rows:
                stats = insert_rows(ctx.conn, "raw_polymarket_ticks", TICK_COLS, tick_rows)
                ctx.conn.commit()
                res.add("raw_polymarket_ticks", stats)
                tick_rows.clear()
            markets_in_batch = 0

        use_v2_api = "/v2/" in str(cfg.clob_url)
        for m in markets_list:
            tok = m["yes_token_id"]
            is_closed = m["resolved_at"] is not None
            if is_closed and (tok in synced_tokens or tok in gone_tokens):
                continue
            clob_attempted += 1
            req_params = (
                {
                    "token_id": tok,
                    "interval": "max",
                    "bucket_seconds": int(cfg.fidelity_min) * 60,
                }
                if use_v2_api
                else {
                    "market": tok,
                    "interval": "max",
                    "fidelity": cfg.fidelity_min,
                }
            )
            try:
                payload = ctx.http.get(cfg.clob_url, params=req_params).json()
            except HttpError as exc:
                if exc.status == 410 and is_closed:
                    clob_attempted -= 1  # expected retirement of closed market, not an outage
                    gone_market_ids.append(m["market_id"])
                    gone_tokens.add(tok)
                    continue
                clob_failed[m["market_id"]] = f"{type(exc).__name__}: {exc}"
                log.warning(
                    "polymarket_clob_fetch_failed",
                    extra={"market_id": m["market_id"], "token": tok, "error": str(exc)},
                )
                continue
            except Exception as exc:  # noqa: BLE001
                clob_failed[m["market_id"]] = f"{type(exc).__name__}: {exc}"
                log.warning(
                    "polymarket_clob_fetch_failed",
                    extra={"market_id": m["market_id"], "token": tok, "error": str(exc)},
                )
                continue
            if not isinstance(payload, dict):
                continue
            pts = parse_price_history(tok, payload, until=until, volume_usd=m["volume_usd"])
            if not pts:
                continue
            tick_rows.extend(pts)
            markets_in_batch += 1
            if is_closed:
                synced_tokens.add(tok)
            if markets_in_batch >= FLUSH_MARKETS:
                _flush_ticks()

        _flush_ticks()

        if gone_market_ids:
            marked = mark_markets_gone(ctx.conn, gone_market_ids)
            ctx.conn.commit()
            log.info(
                "polymarket_clob_gone_marked",
                extra={"count": marked},
            )

        if clob_failed and exceeds_failure_budget(len(clob_failed), clob_attempted):
            raise RuntimeError(
                f"{len(clob_failed)}/{clob_attempted} Polymarket CLOB fetches failed: "
                f"{dict(list(clob_failed.items())[:10])}"
            )

        res.cursor = {
            "last_until": until.isoformat(),
            "synced_closed_count": sum(
                1
                for m in markets_list
                if m["resolved_at"] is not None and m["yes_token_id"] in synced_tokens
            ),
            "gone_closed_count": sum(
                1
                for m in markets_list
                if m["resolved_at"] is not None and m["yes_token_id"] in gone_tokens
            ),
        }
        return res
