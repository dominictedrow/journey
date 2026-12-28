"""Portfolio API routes: summary, P&L + S&P overlay, positions, per-stock held history, orders."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from qt.dashboard.db import get_state, role_label, to_float, to_iso

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])


def _latest_prices(conn: Any, asset_ids: list[int]) -> dict[int, float]:
    if not asset_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (asset_id) asset_id, close
            FROM raw_prices
            WHERE asset_id = ANY(%s)
              AND timeframe = '1d'
              AND ts >= now() - interval '30 days'
              AND close IS NOT NULL
            ORDER BY asset_id, ts DESC
            """,
            (asset_ids,),
        )
        return {int(r[0]): to_float(r[1]) for r in cur.fetchall()}


@router.get("/summary")
def portfolio_summary(request: Request) -> dict:
    st = get_state(request)
    epoch = st.settings.config.rules.epoch_start
    with st.connect() as conn:
        with conn.cursor() as cur:
            if epoch is not None and datetime.now(UTC).date() >= epoch:
                cur.execute(
                    """
                    SELECT date, nav, cash, sleeve_weights, mode, drawdown
                    FROM portfolio_daily
                    WHERE date >= %s
                    ORDER BY date DESC
                    LIMIT 2
                    """,
                    (epoch,),
                )
            else:
                cur.execute(
                    """
                    SELECT date, nav, cash, sleeve_weights, mode, drawdown
                    FROM portfolio_daily
                    ORDER BY date DESC
                    LIMIT 2
                    """
                )
            daily_rows = cur.fetchall()

            cur.execute(
                """
                SELECT p.asset_id, p.ticker, p.asset_class, p.qty, p.avg_cost, p.tier,
                       a.name, a.gics_sector
                FROM positions p
                LEFT JOIN assets a ON a.asset_id = p.asset_id
                WHERE p.qty <> 0
                ORDER BY abs(p.qty * p.avg_cost) DESC
                """
            )
            pos_rows = cur.fetchall()

        prices = _latest_prices(conn, [int(r[0]) for r in pos_rows])

    latest = daily_rows[0] if daily_rows else None
    prev = daily_rows[1] if len(daily_rows) > 1 else None

    holdings: list[dict[str, Any]] = []
    sector_totals: dict[str, float] = {}
    positions_mv = 0.0
    unrealized_pnl = 0.0

    for asset_id, ticker, asset_class, qty, avg_cost, tier, name, sector in pos_rows:
        q = to_float(qty)
        cost = to_float(avg_cost)
        px = prices.get(int(asset_id), cost)
        mv = q * px
        pnl = q * (px - cost)
        positions_mv += mv
        unrealized_pnl += pnl
        sec = sector or ("Crypto" if (asset_class or "").lower() == "crypto" else "Other")
        sector_totals[sec] = sector_totals.get(sec, 0.0) + max(mv, 0.0)
        holdings.append(
            {
                "asset_id": int(asset_id),
                "ticker": ticker,
                "name": name or ticker,
                "asset_type": asset_class or "equity",
                "portfolio_role": role_label(tier, asset_class),
                "market_value": round(mv, 2),
                "pnl_usd": round(pnl, 2),
                "sector": sec,
            }
        )

    default_nav = float(st.settings.config.rules.nav)
    nav = to_float(latest[1]) if latest else (positions_mv if positions_mv > 0 else default_nav)
    cash = to_float(latest[2]) if latest else (0.0 if positions_mv > 0 else default_nav)
    if cash > 0:
        holdings.append(
            {
                "asset_id": -1,
                "ticker": "CASH",
                "name": "USD Cash",
                "asset_type": "cash",
                "portfolio_role": "Cash Reserve",
                "market_value": round(cash, 2),
                "pnl_usd": 0.0,
                "sector": "Cash",
            }
        )
        sector_totals["Cash"] = sector_totals.get("Cash", 0.0) + cash

    total_mv = sum(max(h["market_value"], 0.0) for h in holdings) or 1.0
    for h in holdings:
        h["weight"] = round(max(h["market_value"], 0.0) / total_mv, 4)

    sector_slice = [
        {"sector": sec, "value": round(val, 2), "weight": round(val / total_mv, 4)}
        for sec, val in sorted(sector_totals.items(), key=lambda kv: kv[1], reverse=True)
    ]

    day_pnl = (to_float(latest[1]) - to_float(prev[1])) if (latest and prev) else 0.0
    day_pnl_pct = (
        (day_pnl / to_float(prev[1], 1.0)) if (latest and prev and to_float(prev[1]) > 0) else 0.0
    )

    return {
        "asof": to_iso(latest[0]) if latest else None,
        "nav": round(nav, 2),
        "cash": round(cash, 2),
        "positions_value": round(positions_mv, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "day_pnl": round(day_pnl, 2),
        "day_pnl_pct": round(day_pnl_pct, 6),
        "drawdown": to_float(latest[5]) if latest else 0.0,
        "mode": (latest[4] if latest and latest[4] else st.settings.config.dashboard.default_mode),
        "profile": st.settings.profile,
        "position_count": len(pos_rows),
        "holdings_pie": holdings,
        "sector_pie": sector_slice,
    }


@router.get("/pnl")
def portfolio_pnl(
    request: Request,
    range: str = Query(default="ALL", pattern="^(1W|1M|3M|YTD|ALL)$"),
) -> dict:
    st = get_state(request)
    bench_ticker = st.settings.config.dashboard.benchmark_ticker
    today = datetime.now(UTC).date()
    cutoff: date | None = None
    if range == "1W":
        cutoff = today - timedelta(days=7)
    elif range == "1M":
        cutoff = today - timedelta(days=30)
    elif range == "3M":
        cutoff = today - timedelta(days=90)
    elif range == "YTD":
        cutoff = date(today.year, 1, 1)
    epoch = st.settings.config.rules.epoch_start
    if epoch is not None and today >= epoch:
        cutoff = max(cutoff, epoch) if cutoff is not None else epoch

    with st.connect() as conn:
        with conn.cursor() as cur:
            if cutoff is not None:
                cur.execute(
                    """
                    SELECT date, nav, cash, drawdown
                    FROM portfolio_daily
                    WHERE date >= %s
                    ORDER BY date ASC
                    """,
                    (cutoff,),
                )
            else:
                cur.execute(
                    """
                    SELECT date, nav, cash, drawdown
                    FROM portfolio_daily
                    ORDER BY date ASC
                    """
                )
            nav_rows = cur.fetchall()

            bench_map: dict[date, float] = {}
            if nav_rows:
                first_d = nav_rows[0][0]
                first_ts = datetime(first_d.year, first_d.month, first_d.day, tzinfo=UTC)
                cur.execute(
                    """
                    SELECT rp.ts::date AS d, rp.close
                    FROM raw_prices rp
                    JOIN assets a ON a.asset_id = rp.asset_id
                    WHERE a.ticker = %s
                      AND rp.timeframe = '1d'
                      AND rp.ts >= %s
                      AND rp.close IS NOT NULL
                    ORDER BY rp.ts ASC
                    """,
                    (bench_ticker, first_ts),
                )
                for d, close in cur.fetchall():
                    bench_map[d] = to_float(close)

    if not nav_rows:
        return {"range": range, "benchmark": bench_ticker, "series": []}

    start_nav = to_float(nav_rows[0][1], 1.0) or 1.0
    # Find first available benchmark close on or after start date
    first_bench: float | None = None
    last_bench: float | None = None
    series = []
    for d, nav, cash, dd in nav_rows:
        nv = to_float(nav)
        if d in bench_map:
            last_bench = bench_map[d]
            if first_bench is None:
                first_bench = last_bench
        sp_norm = (
            round(start_nav * (last_bench / first_bench), 2)
            if (first_bench and last_bench and first_bench > 0)
            else None
        )
        sp_return_pct = (
            round(((last_bench / first_bench) - 1.0) * 100.0, 4)
            if (first_bench and last_bench and first_bench > 0)
            else None
        )
        port_return_pct = round(((nv / start_nav) - 1.0) * 100.0, 4)
        series.append(
            {
                "date": d.isoformat(),
                "nav": round(nv, 2),
                "cash": round(to_float(cash), 2),
                "drawdown": round(to_float(dd) * 100.0, 3),
                "portfolio_return_pct": port_return_pct,
                "benchmark_value": sp_norm,
                "benchmark_return_pct": sp_return_pct,
            }
        )

    return {
        "range": range,
        "benchmark": bench_ticker,
        "start_nav": round(start_nav, 2),
        "series": series,
    }


@router.get("/positions")
def portfolio_positions(request: Request) -> dict:
    st = get_state(request)
    with st.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.asset_id, p.ticker, a.name, p.asset_class, p.tier,
                       p.qty, p.avg_cost, p.entry_price, p.entry_date, p.opened_at,
                       p.stop_price, p.peak_price, p.days_held, p.sessions_held,
                       a.gics_sector
                FROM positions p
                LEFT JOIN assets a ON a.asset_id = p.asset_id
                WHERE p.qty <> 0
                ORDER BY abs(p.qty * p.avg_cost) DESC
                """
            )
            rows = cur.fetchall()
        prices = _latest_prices(conn, [int(r[0]) for r in rows])

    out = []
    for (
        asset_id,
        ticker,
        name,
        asset_class,
        tier,
        qty,
        avg_cost,
        entry_price,
        entry_date,
        opened_at,
        stop_price,
        peak_price,
        days_held,
        sessions_held,
        sector,
    ) in rows:
        q = to_float(qty)
        cost = to_float(avg_cost) or to_float(entry_price)
        px = prices.get(int(asset_id), cost)
        mv = q * px
        pnl_usd = q * (px - cost)
        pnl_pct = ((px - cost) / cost * 100.0) if cost > 0 else 0.0
        day_bought = entry_date or (opened_at.date() if isinstance(opened_at, datetime) else None)
        out.append(
            {
                "asset_id": int(asset_id),
                "ticker": ticker,
                "name": name or ticker,
                "asset_type": asset_class or "equity",
                "portfolio_role": role_label(tier, asset_class),
                "sector": sector
                or ("Crypto" if (asset_class or "").lower() == "crypto" else "Other"),
                "num_shares": round(q, 6),
                "avg_cost": round(cost, 4),
                "current_price": round(px, 4),
                "market_value": round(mv, 2),
                "pnl_usd": round(pnl_usd, 2),
                "pnl_pct": round(pnl_pct, 2),
                "day_bought": to_iso(day_bought),
                "stop_price": round(to_float(stop_price), 4) if stop_price is not None else None,
                "peak_price": round(to_float(peak_price), 4) if peak_price is not None else None,
                "days_held": int(days_held or 0),
                "sessions_held": int(sessions_held or 0),
            }
        )
    return {"positions": out}


@router.get("/position/{asset_id}/history")
def position_history(asset_id: int, request: Request) -> dict:
    """Price series for an asset strictly over the window it has been held in the portfolio."""
    st = get_state(request)
    with st.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.ticker, a.name, p.asset_class, p.tier, p.qty,
                       p.avg_cost, p.entry_price, p.entry_date, p.opened_at, p.stop_price
                FROM positions p
                LEFT JOIN assets a ON a.asset_id = p.asset_id
                WHERE p.asset_id = %s
                LIMIT 1
                """,
                (asset_id,),
            )
            pos = cur.fetchone()
            if pos is None:
                raise HTTPException(status_code=404, detail=f"position {asset_id} not found")

            (
                ticker,
                name,
                asset_class,
                tier,
                qty,
                avg_cost,
                entry_price,
                entry_date,
                opened_at,
                stop_price,
            ) = pos
            since_date = entry_date or (
                opened_at.date()
                if isinstance(opened_at, datetime)
                else datetime.now(UTC).date() - timedelta(days=30)
            )

            since_ts = datetime(since_date.year, since_date.month, since_date.day, tzinfo=UTC)
            cur.execute(
                """
                SELECT ts, open, high, low, close, volume
                FROM raw_prices
                WHERE asset_id = %s
                  AND timeframe = '1d'
                  AND ts >= %s
                  AND close IS NOT NULL
                ORDER BY ts ASC
                """,
                (asset_id, since_ts),
            )
            bars = cur.fetchall()

            # Fallback: if no daily bars since entry_date yet (bought today), pull recent daily bars
            if not bars:
                cur.execute(
                    """
                    SELECT ts, open, high, low, close, volume
                    FROM raw_prices
                    WHERE asset_id = %s
                      AND timeframe = '1d'
                      AND ts >= now() - interval '60 days'
                      AND close IS NOT NULL
                    ORDER BY ts DESC
                    LIMIT 30
                    """,
                    (asset_id,),
                )
                bars = list(reversed(cur.fetchall()))

    entry_px = to_float(entry_price) or to_float(avg_cost)
    return {
        "asset_id": asset_id,
        "ticker": ticker,
        "name": name or ticker,
        "asset_type": asset_class or "equity",
        "portfolio_role": role_label(tier, asset_class),
        "day_bought": to_iso(since_date),
        "entry_price": round(entry_px, 4),
        "stop_price": round(to_float(stop_price), 4) if stop_price is not None else None,
        "num_shares": round(to_float(qty), 6),
        "bars": [
            {
                "time": ts.date().isoformat() if isinstance(ts, datetime) else str(ts),
                "open": round(to_float(o), 4),
                "high": round(to_float(h), 4),
                "low": round(to_float(lo), 4),
                "close": round(to_float(c), 4),
                "volume": round(to_float(v), 2),
            }
            for ts, o, h, lo, c, v in bars
        ],
    }


@router.get("/orders")
def portfolio_orders(
    request: Request,
    limit: int = Query(default=40, ge=1, le=200),
) -> dict:
    """Recent orders & fills formatted for Order History tiles and Day Trading history."""
    st = get_state(request)
    with st.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT o.order_id, o.asset_id, a.ticker, a.name, a.asset_class,
                       po.tier, o.side, o.qty, o.filled_qty, o.avg_fill, o.limit_price,
                       o.status, o.submitted_at, o.filled_at, p.avg_cost
                FROM orders o
                LEFT JOIN assets a ON a.asset_id = o.asset_id
                LEFT JOIN proposed_orders po ON po.proposed_id = o.proposed_id
                LEFT JOIN positions p ON p.asset_id = o.asset_id
                ORDER BY COALESCE(o.filled_at, o.submitted_at) DESC NULLS LAST
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
        prices = _latest_prices(conn, [int(r[1]) for r in rows if r[1] is not None])

    items = []
    for (
        order_id,
        asset_id,
        ticker,
        name,
        asset_class,
        tier,
        side,
        qty,
        filled_qty,
        avg_fill,
        limit_price,
        status,
        submitted_at,
        filled_at,
        pos_avg_cost,
    ) in rows:
        filled = to_float(filled_qty)
        shares = filled if filled > 0 else to_float(qty)
        fill_px = to_float(avg_fill) or to_float(limit_price)
        cur_px = prices.get(int(asset_id), fill_px) if asset_id is not None else fill_px
        status_lc = str(status or "").lower()
        is_executed = filled > 0 or status_lc in ("filled", "partially_filled")
        pnl_usd = 0.0
        if is_executed and fill_px > 0 and shares > 0:
            if str(side or "").lower() == "buy":
                pnl_usd = shares * (cur_px - fill_px)
            elif pos_avg_cost is not None:
                pnl_usd = shares * (fill_px - to_float(pos_avg_cost))
        ts = filled_at or submitted_at
        items.append(
            {
                "order_id": str(order_id),
                "asset_id": int(asset_id) if asset_id is not None else None,
                "ticker": ticker or "—",
                "name": name or ticker or "Unknown",
                "asset_type": asset_class or "equity",
                "portfolio_role": role_label(tier, asset_class),
                "side": str(side or "").upper(),
                "num_shares": round(shares, 6),
                "fill_price": round(fill_px, 4),
                "pnl_usd": round(pnl_usd, 2),
                "status": status or "unknown",
                "day_bought": to_iso(ts.date() if isinstance(ts, datetime) else ts),
                "timestamp": to_iso(ts),
            }
        )
    return {"orders": items}
