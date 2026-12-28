"""Hard constraints, minimum trade, switching hurdle and hysteresis (spec "Hard constraints").
Worker W3."""

from __future__ import annotations

import math

import pandas as pd

from qt.common.config import RulesCfg
from qt.rules.reasons import Reason
from qt.rules.types import Blocked, EngineInput

CRYPTO_MAJORS = ("BTC/USD", "ETH/USD", "SOL/USD")  # not "altcoins" for the single-altcoin cap
_EPS = 1e-12
_EARNINGS_TIERS = ("standards", "satellites")


def apply_constraints(
    targets: pd.Series, tiers: pd.Series, inp: EngineInput, cfg: RulesCfg
) -> tuple[pd.Series, list[Blocked]]:
    """Clip or reject target weights (asset_id -> weight; tiers: asset_id -> tier). Clipped weight
    goes to cash. In this order:
    1. Single stock <= max_single_stock (clip, BLOCK_SINGLE_CAP); single altcoin <=
       max_single_altcoin.
    2. Sector: equities per GICS sector <= max_sector_of_equity_sleeve * allocation.equity (ETFs
       exempt); trim the lowest-c active names first, never protected tiers (BLOCK_SECTOR).
    3. Redundancy: a NEW entry (not held) with 63-day return corr > redundancy_max_corr to a holding
       or another new entry in the same tier is rejected; the higher-c name is kept
       (BLOCK_REDUNDANT). Protected (core) tiers are exempt if protected_exempt_redundancy.
    4. Liquidity: |target - current| * nav <= max_adv_fraction[class] * adv_usd (clip,
       BLOCK_LIQUIDITY). Protected tiers are exempt if protected_exempt_liquidity (D-064).
    5. Earnings blackout: a NEW standards/satellites entry with earn_sessions_next <=
       earnings_blackout_sessions is rejected (BLOCK_EARNINGS).
    Current weights come from inp.book.weights(inp.prices). Every clip/reject logs a Blocked."""
    cc = cfg.constraints
    cand = inp.candidates
    book = inp.book
    t = targets.astype(float).copy()
    blocked: list[Blocked] = []
    nav = book.nav(inp.prices)
    cur = book.weights(inp.prices).reindex(t.index).fillna(0.0)

    def col(name: str, a: int) -> object:
        return cand.at[a, name] if a in cand.index and name in cand.columns else float("nan")

    def tier_of(a: int) -> str | None:
        if a in tiers.index:
            return tiers[a]
        return book.positions[a].tier if a in book.positions else None

    def core(a: int) -> bool:
        tier = tier_of(a)
        return tier is not None and tier in cfg.tiers and cfg.tiers[tier].protected

    def c_of(a: int) -> float:
        v = col("c", a)
        return float("-inf") if pd.isna(v) else float(v)

    # 1. single-name caps
    for a in t.index:
        ac, tk = col("asset_class", a), col("ticker", a)
        cap = None
        if ac == "equity":
            cap = cc.max_single_stock
        elif ac == "crypto" and tk not in CRYPTO_MAJORS:
            cap = cc.max_single_altcoin
        if cap is not None and t[a] > cap + _EPS:
            blocked.append(Blocked(a, Reason.BLOCK_SINGLE_CAP, f"{t[a]:.4f} -> {cap:.4f}"))
            t[a] = cap

    # 2. sector cap: lowest c trimmed first, protected tiers untouched, ETFs exempt
    sector_cap = cc.max_sector_of_equity_sleeve * cfg.allocation.equity
    sectors = {
        a: col("sector", a)
        for a in t.index
        if col("asset_class", a) == "equity" and not pd.isna(col("sector", a))
    }
    for sec in sorted(set(sectors.values())):
        members = [a for a, s in sectors.items() if s == sec and t[a] > 0]
        excess = sum(t[a] for a in members) - sector_cap
        for a in sorted(members, key=c_of):
            if excess <= _EPS:
                break
            tier = tier_of(a)
            if tier is None or cfg.tiers[tier].protected:
                continue
            cut = min(t[a], excess)
            t[a] -= cut
            excess -= cut
            blocked.append(Blocked(a, Reason.BLOCK_SECTOR, f"{sec}: trimmed {cut:.4f}"))

    # 3. redundancy: new entries vs same-tier holdings and higher-c new entries
    new = [a for a in t.index if t[a] > 0 and a not in book.positions
           and not (cc.protected_exempt_redundancy and core(a))]  # fmt: skip
    if new:
        corr = inp.returns.tail(cc.redundancy_window_days).corr()

        def too_close(a: int, b: int) -> bool:
            if a not in corr.index or b not in corr.columns:
                return False  # no return history: the correlation can't be measured
            return bool(corr.at[a, b] > cc.redundancy_max_corr)

        kept: list[int] = []
        held = [a for a in t.index if a in book.positions and t[a] > 0]
        for a in sorted(new, key=c_of, reverse=True):
            same = [b for b in held + kept if tier_of(b) == tier_of(a)]
            hit = next((b for b in same if too_close(a, b)), None)
            if hit is None:
                kept.append(a)
            else:
                blocked.append(Blocked(a, Reason.BLOCK_REDUNDANT, f"corr with {hit}"))
                t[a] = 0.0

    # 4. liquidity (unknown ADV: buys are held at the current weight, sales go through)
    for a in t.index:
        frac = cc.max_adv_fraction.get(col("asset_class", a))
        if frac is None or (cc.protected_exempt_liquidity and core(a)):
            continue
        adv = col("adv_usd", a)
        delta = t[a] - cur[a]
        if pd.isna(adv):
            new_t = min(t[a], cur[a])
        else:
            max_w = frac * float(adv) / nav
            new_t = cur[a] + math.copysign(max_w, delta) if abs(delta) > max_w + _EPS else t[a]
        if abs(new_t - t[a]) > _EPS:
            blocked.append(Blocked(a, Reason.BLOCK_LIQUIDITY, f"{t[a]:.4f} -> {new_t:.4f}"))
            t[a] = new_t

    # 5. earnings blackout for new standards/satellites
    for a in t.index:
        if t[a] <= 0 or a in book.positions or tier_of(a) not in _EARNINGS_TIERS:
            continue
        e = col("earn_sessions_next", a)
        if not pd.isna(e) and e <= cc.earnings_blackout_sessions:
            blocked.append(Blocked(a, Reason.BLOCK_EARNINGS, f"{e:g} sessions to earnings"))
            t[a] = 0.0

    return t, blocked


def min_trade(
    delta: pd.Series, targets: pd.Series, cfg: RulesCfg
) -> tuple[pd.Series, list[Blocked]]:
    """Zero out |delta| < min_trade (BLOCK_MIN_TRADE). A full exit (target 0) is never dropped."""
    out = delta.astype(float).copy()
    blocked: list[Blocked] = []
    for a in out.index:
        d = out[a]
        if d != 0 and abs(d) < cfg.constraints.min_trade and targets.get(a, 0.0) != 0:
            blocked.append(Blocked(a, Reason.BLOCK_MIN_TRADE, f"|{d:.5f}| below minimum"))
            out[a] = 0.0
    return out, blocked


def switching_hurdle(
    new_c: pd.Series, held_c: pd.Series, slots: int, cfg: RulesCfg
) -> tuple[list[int], list[tuple[int, int]]]:
    """One tier. new_c: candidates not held (asset_id -> c), held_c: current holdings. Free slots
    are
    filled by highest c. When the tier is full, a candidate replaces the worst-c holding only if
    c_new - c_worst >= switching_hurdle (repeat while it holds). Returns (entries, replacements as
    (new_id, replaced_id))."""
    cands = new_c.dropna().sort_values(ascending=False)
    held = held_c.dropna().sort_values()  # worst first
    free = max(slots - len(held_c), 0)
    entries = [int(a) for a in cands.index[:free]]
    swaps: list[tuple[int, int]] = []
    for (n, cn), (w, cw) in zip(cands.iloc[free:].items(), held.items(), strict=False):
        if cn - cw < cfg.constraints.switching_hurdle - _EPS:
            break
        swaps.append((int(n), int(w)))
    return entries, swaps


def hysteresis_keep(c: pd.Series, low_c_runs: pd.Series, cfg: RulesCfg) -> pd.Series:
    """bool per held active asset_id: True unless c < hysteresis_exit_c on hysteresis_exit_runs
    consecutive runs (low_c_runs counts them). Names below their entry threshold but not yet out by
    hysteresis stay held."""
    cc = cfg.constraints
    runs = low_c_runs.reindex(c.index).fillna(0)
    return ~((c < cc.hysteresis_exit_c) & (runs >= cc.hysteresis_exit_runs))
