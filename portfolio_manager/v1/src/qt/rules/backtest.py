"""Daily rules-engine backtest (component doc section 9). DB-free: data comes in as arguments.

At each close T: advance the book's counters, build the input, ``run_cycle``, then fill the orders
at the ``fills`` row keyed (T, asset_id), which holds session T+1's vwap/open. Fractional qty.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date

import pandas as pd

from qt.common.config import Config
from qt.rules.engine import run_cycle
from qt.rules.types import Book, EngineInput, EngineState, Position
from qt.validation.costs import cost_rate
from qt.validation.holdout import check_scoring
from qt.validation.metrics import max_drawdown, sharpe, sortino

log = logging.getLogger(__name__)
FILL_COLS = ["session", "asset_id", "side", "qty", "price", "notional", "cost", "reason",
             "fallback"]  # fmt: skip


@dataclass(frozen=True)
class BacktestRun:
    nav: pd.Series  # by decision session, marked at that close before the next fills
    fills: pd.DataFrame  # FILL_COLS; session = the fill session
    modes: pd.Series  # engine mode per cycle
    cap_cuts: pd.Series  # BLOCK_ORDER_CAP count per cycle
    reasons: Counter  # reason code -> count (filled orders and blocked orders)
    cash: pd.Series  # cash / NAV by decision session, after that cycle's fills (0 on the last)
    cash_skipped: int = 0  # buys scaled down or dropped because cash would go negative
    delists: int = 0  # held names force-liquidated for want of a price (reason "DELIST")


def _price(fills: pd.DataFrame, key: tuple, fill_col: str) -> tuple[float, bool]:
    """(price, fallback_used); NaN price when both fill_col and open are missing."""
    try:
        row = fills.loc[key]
    except KeyError:
        return float("nan"), False
    p = float(row[fill_col])
    if not math.isnan(p):
        return p, False
    return float(row["open"]), True


def run_backtest(
    sessions: Sequence[date],
    build_input: Callable[[date, Book, EngineState, frozenset[int]], EngineInput],
    fills: pd.DataFrame,
    cfg: Config,
    fill_col: str = "vwap",
    cost_stress: float = 1.0,
) -> BacktestRun:
    check_scoring(list(sessions), cfg.validation.holdout)  # the sealed holdout is never touched
    nav0 = float(cfg.rules.nav)
    book = Book(cash=nav0, peak_nav=nav0, prev_nav=nav0)
    state, bought, prev = EngineState(), frozenset(), None
    haircut, last_px, rows_delist = float(cfg.rules.backtest.delist_haircut), {}, []
    n_skip = 0
    navs, modes, cuts, rows, cashes = {}, {}, {}, [], {}
    reasons: Counter = Counter()
    for i, t in enumerate(sessions):
        days = (t - prev).days if prev else 0
        pos = {a: replace(p, sessions_held=p.sessions_held + 1, days_held=p.days_held + days)
               for a, p in book.positions.items()}  # fmt: skip
        book = replace(book, positions=pos)
        inp = build_input(t, book, state, bought)
        liquidated = False
        for a in list(pos):  # a held name with no price: delisted, liquidate at the last close
            px_t = float(inp.candidates["price"].reindex([a]).iloc[0])
            if math.isnan(px_t):
                p = pos.pop(a)
                lp = last_px.get(a, p.entry_price) * (1 - haircut)
                book = replace(book, cash=book.cash + p.qty * lp, positions=pos)
                liquidated = True
                rows_delist.append((t, a, "sell", p.qty, lp, p.qty * lp, 0.0, "DELIST", False))
                log.warning("%s asset %s: no price, delisted; liquidated at %.4f", t, a, lp)
            else:
                last_px[a] = px_t
        if liquidated:
            inp = build_input(t, book, state, bought)
        res = run_cycle(inp, cfg.rules)
        state, prev = res.state, t
        nav = inp.book.nav(inp.prices)
        book = replace(inp.book, positions=dict(res.positions), peak_nav=max(book.peak_nav, nav),
                       prev_nav=nav)  # fmt: skip
        navs[t], modes[t] = nav, res.mode.value
        cuts[t] = sum(b.reason.value == "BLOCK_ORDER_CAP" for b in res.blocked)
        reasons.update(b.reason.value for b in res.blocked)
        bought = frozenset()
        if i + 1 == len(sessions):
            continue  # no next session to fill on
        fill_day, cash, positions, new = sessions[i + 1], book.cash, dict(book.positions), set()
        for o in sorted(res.orders, key=lambda o: o.side != "sell"):  # sells first, stable
            aid = o.asset_id
            cls = (positions[aid].asset_class if aid in positions
                   else str(inp.candidates.loc[aid, "asset_class"]))
            px, fb = _price(fills, (t, aid), fill_col)
            if fb:
                log.warning("%s asset %s: %s NaN, filled at open", t, aid, fill_col)
            if math.isnan(px):
                log.warning("%s asset %s: no fill price, order skipped", t, aid)
                continue
            if o.side == "sell" and aid not in positions:
                log.warning("%s asset %s: sell of an unheld asset skipped", t, aid)
                continue
            if o.side == "sell":
                p = positions[aid]
                if o.target_weight <= 1e-12 or o.notional / px >= p.qty:
                    qty = p.qty
                    del positions[aid]
                else:
                    qty = o.notional / px
                    positions[aid] = replace(p, qty=p.qty - qty)
            else:
                rate = cost_rate(cls, cfg.validation, cost_stress)
                room = max(cash, 0.0) / (1 + rate)  # notional affordable with its cost
                if o.notional > room + 1e-9:
                    n_skip += 1
                    log.warning("%s asset %s: buy %.2f exceeds cash, %s", t, aid, o.notional,
                                "scaled down" if room > 1e-9 else "skipped")
                    if room <= 1e-9:
                        continue
                qty = min(o.notional, room) / px
                if aid in positions:
                    p = positions[aid]
                    q = p.qty + qty
                    positions[aid] = replace(
                        p, qty=q, entry_price=(p.entry_price * p.qty + px * qty) / q)
                else:
                    positions[aid] = Position(
                        aid, o.ticker, cls, res.log["tiers"][aid], qty, fill_day, px,
                        float(inp.candidates.loc[aid, "atr"]), px)
                new.add(aid)
            notional = qty * px
            cost = notional * cost_rate(cls, cfg.validation, cost_stress)
            cash += (notional if o.side == "sell" else -notional) - cost
            rows.append((fill_day, aid, o.side, qty, px, notional, cost, o.reason.value, fb))
            reasons[o.reason.value] += 1
        book, bought = replace(book, cash=cash, positions=positions), frozenset(new)
        cashes[t] = cash / nav if nav > 0 else 0.0  # ponytail: marked at T prices, not fill prices
    rows = sorted(rows + rows_delist, key=lambda r: r[0])
    return BacktestRun(pd.Series(navs, dtype=float), pd.DataFrame(rows, columns=FILL_COLS),
                       pd.Series(modes, dtype=object), pd.Series(cuts, dtype=int), reasons,
                       pd.Series(cashes, dtype=float), n_skip, len(rows_delist))


def summarize(run: BacktestRun, periods_per_year: int = 252) -> dict:
    r = run.nav.pct_change().dropna()
    f = run.fills
    buys = f[f.side == "buy"]
    frac = (buys.qty - buys.qty.map(math.floor)) * buys.price  # notional lost to whole shares
    return {
        "sharpe": sharpe(r, periods_per_year), "sortino": sortino(r, periods_per_year),
        "mdd": max_drawdown(r),
        "turnover": float(f.notional.abs().sum() / run.nav.mean() * periods_per_year
                          / max(len(run.nav), 1)),
        "mode_days": dict(Counter(run.modes)),
        "reasons": dict(run.reasons),
        "cap_cuts": int(run.cap_cuts.sum()),
        "cash_skipped_buys": run.cash_skipped, "delists": run.delists,
        "fallback_fills": int(f.fallback.sum()),
        "zero_share_buys": int((buys.qty < 1.0).sum()),
        "rounding_loss_usd": float(frac.sum()),
    }  # fmt: skip
