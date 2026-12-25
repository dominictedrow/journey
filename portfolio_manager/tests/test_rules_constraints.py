"""Phase 5 hard constraints, minimum trade, switching hurdle, hysteresis (hand-worked values)."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load
from qt.rules.constraints import (
    apply_constraints,
    hysteresis_keep,
    min_trade,
    switching_hurdle,
)
from qt.rules.reasons import Reason
from qt.rules.types import Book, EngineInput, EngineState, Position, Regime

BIG = 1e12  # ADV that never binds


@pytest.fixture(scope="module")
def cfg():
    return load().config.rules


def cands(rows: dict[int, dict]) -> pd.DataFrame:
    base = dict(ticker="X", asset_class="equity", sector="Tech", c=0.7, price=100.0, adv_usd=BIG,
                earn_sessions_next=float("nan"))  # fmt: skip
    return pd.DataFrame({a: {**base, **r} for a, r in rows.items()}).T.astype(
        {"c": float, "price": float, "adv_usd": float, "earn_sessions_next": float}
    )


def make_input(cand, positions=None, cash=10000.0, returns=None) -> EngineInput:
    return EngineInput(
        asof=datetime(2025, 3, 3, 21, 0), session=date(2025, 3, 3), is_monday_cycle=True,
        book=Book(cash=cash, positions=positions or {}), candidates=cand,
        regime=Regime("goldilocks", 0.1, 0.0),
        returns=returns if returns is not None else pd.DataFrame(index=range(63)),
        state=EngineState(),
    )  # fmt: skip


def held(aid: int, tier: str, qty: float = 1.0) -> Position:
    return Position(aid, "X", "equity", tier, qty, date(2025, 1, 2), 100.0, 2.0, 100.0)


def run(targets: dict, tiers: dict, inp, cfg):
    return apply_constraints(pd.Series(targets, dtype=float), pd.Series(tiers), inp, cfg)


def codes(blocked) -> list[tuple[int, Reason]]:
    return [(b.asset_id, b.reason) for b in blocked]


# ---- 1. single-name caps ---------------------------------------------------------------------
def test_single_stock_clipped_to_8pct(cfg):
    inp = make_input(cands({1: {}, 2: {"asset_class": "etf"}}))
    t, b = run({1: 0.10, 2: 0.10}, {1: "standards", 2: "supports"}, inp, cfg)
    # stock 0.10 -> 0.08 (clip); ETF is not a single stock -> unchanged
    assert t[1] == pytest.approx(0.08) and t[2] == 0.10
    assert codes(b) == [(1, Reason.BLOCK_SINGLE_CAP)]


def test_single_altcoin_cap_and_majors_exempt(cfg):
    inp = make_input(cands({
        1: {"asset_class": "crypto", "ticker": "DOGE/USD"},
        2: {"asset_class": "crypto", "ticker": "BTC/USD"},
    }))  # fmt: skip
    t, b = run({1: 0.04, 2: 0.102}, {1: "crypto_risk", 2: "crypto_core"}, inp, cfg)
    # altcoin 0.04 -> 0.0255; BTC 0.102 stays
    assert t[1] == pytest.approx(0.0255) and t[2] == 0.102
    assert codes(b) == [(1, Reason.BLOCK_SINGLE_CAP)]


# ---- 2. sector -------------------------------------------------------------------------------
def test_sector_cap_trims_lowest_c_first_and_exempts_etf(cfg):
    inp = make_input(cands({
        1: {"c": 0.70}, 2: {"c": 0.60}, 3: {"c": 0.65},
        4: {"asset_class": "etf", "c": 0.1},  # ETF in the same sector label: exempt
    }))  # fmt: skip
    tiers = {1: "standards", 2: "satellites", 3: "leaders", 4: "supports"}
    t, b = run({1: 0.08, 2: 0.08, 3: 0.08, 4: 0.08}, tiers, inp, cfg)
    # cap = 0.30 * 0.735 = 0.2205; equities 0.24 -> excess 0.0195 cut from lowest c (id 2)
    assert t[2] == pytest.approx(0.08 - 0.0195)
    assert (t[1], t[3], t[4]) == (0.08, 0.08, 0.08)
    assert codes(b) == [(2, Reason.BLOCK_SECTOR)]


def test_sector_trim_spills_to_next_lowest_c(cfg):
    inp = make_input(cands({1: {"c": 0.70}, 2: {"c": 0.60}, 3: {"c": 0.65}, 4: {"c": 0.68}}))
    tiers = dict.fromkeys(range(1, 5), "standards")
    t, b = run({a: 0.08 for a in range(1, 5)}, tiers, inp, cfg)
    # 0.32 - 0.2205 = 0.0995: id 2 loses 0.08 (to 0), id 3 loses the remaining 0.0195
    assert t[2] == pytest.approx(0.0) and t[3] == pytest.approx(0.08 - 0.0195)
    assert t[1] == 0.08 and t[4] == 0.08
    assert codes(b) == [(2, Reason.BLOCK_SECTOR), (3, Reason.BLOCK_SECTOR)]


def test_sector_never_trims_protected(cfg):
    inp = make_input(cands({1: {"c": 0.1}, 2: {"c": 0.9}, 3: {"c": 0.8}}))
    t, b = run({1: 0.08, 2: 0.08, 3: 0.08}, {1: "anchors", 2: "standards", 3: "leaders"}, inp, cfg)
    # excess 0.0195; the lowest-c name is an Anchor (protected) so id 3 (c 0.8) is trimmed
    assert t[1] == 0.08 and t[2] == 0.08 and t[3] == pytest.approx(0.08 - 0.0195)
    assert codes(b) == [(3, Reason.BLOCK_SECTOR)]


# ---- 3. redundancy ---------------------------------------------------------------------------
def returns_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, 63)
    noise = lambda: rng.normal(0, 0.0005, 63)  # noqa: E731
    return pd.DataFrame({
        10: base,                                 # held
        11: base + noise(),                       # corr ~0.99 with 10
        12: rng.normal(0, 0.01, 63),              # independent
        13: base + noise(),                       # corr ~0.99 with 10 and 11
    })  # fmt: skip


def test_redundancy_rejects_new_entry_correlated_with_holding(cfg):
    inp = make_input(
        cands({10: {}, 11: {"c": 0.8}, 12: {"c": 0.7}}),
        {10: held(10, "standards", 5.0)}, returns=returns_frame(),
    )  # fmt: skip
    tiers = dict.fromkeys((10, 11, 12), "standards")
    t, b = run({10: 0.05, 11: 0.05, 12: 0.05}, tiers, inp, cfg)
    # 11 (new) duplicates holding 10 -> rejected; 12 is independent -> kept
    assert t[11] == 0.0 and t[12] == 0.05 and t[10] == 0.05
    assert codes(b) == [(11, Reason.BLOCK_REDUNDANT)]


def test_redundancy_between_new_entries_keeps_higher_c(cfg):
    inp = make_input(cands({11: {"c": 0.65}, 13: {"c": 0.80}}), returns=returns_frame())
    t, b = run({11: 0.05, 13: 0.05}, {11: "standards", 13: "standards"}, inp, cfg)
    # both new and correlated: the c=0.80 name (13) stays, c=0.65 (11) is rejected
    assert t[13] == 0.05 and t[11] == 0.0
    assert codes(b) == [(11, Reason.BLOCK_REDUNDANT)]


def test_redundancy_only_within_same_tier(cfg):
    inp = make_input(cands({11: {"c": 0.65}, 13: {"c": 0.80}}), returns=returns_frame())
    t, b = run({11: 0.05, 13: 0.05}, {11: "standards", 13: "satellites"}, inp, cfg)
    assert t[11] == 0.05 and t[13] == 0.05 and b == []


# ---- 4. liquidity ----------------------------------------------------------------------------
def test_liquidity_clips_a_buy(cfg):
    inp = make_input(cands({1: {"adv_usd": 20000.0}}))
    t, b = run({1: 0.05}, {1: "standards"}, inp, cfg)
    # 1% of 20000 = $200 = 0.02 of NAV 10000 (target 0.05 -> 0.02)
    assert t[1] == pytest.approx(0.02)
    assert codes(b) == [(1, Reason.BLOCK_LIQUIDITY)]


def test_liquidity_clips_a_sale_and_crypto_fraction(cfg):
    # 50 shares at 100 = 5000, cash 5000, NAV 10000 -> current weight 0.5
    inp = make_input(
        cands({1: {"adv_usd": 20000.0}, 2: {"asset_class": "crypto", "ticker": "BTC/USD",
                                              "adv_usd": 200.0}}),
        {1: held(1, "standards", 50.0)},
        cash=5000.0,
    )  # fmt: skip
    t, b = run({1: 0.0, 2: 0.05}, {1: "standards", 2: "crypto_risk"}, inp, cfg)
    # sale clipped to 0.02 of NAV: 0.5 -> 0.48; crypto 25% of $200 = $50 = 0.005
    assert t[1] == pytest.approx(0.48) and t[2] == pytest.approx(0.005)
    assert {(1, Reason.BLOCK_LIQUIDITY), (2, Reason.BLOCK_LIQUIDITY)} == set(codes(b))


def test_core_exempt_from_liquidity_and_redundancy(cfg):
    """D-064: protected (core) tiers reach their target despite thin ADV or high correlation."""
    cc = cfg.constraints
    assert cc.protected_exempt_liquidity and cc.protected_exempt_redundancy
    inp = make_input(
        cands({10: {"asset_class": "crypto", "ticker": "BTC/USD", "adv_usd": 200.0},
               11: {"asset_class": "crypto", "ticker": "ETH/USD", "adv_usd": 200.0}}),
        returns=returns_frame(),
    )  # fmt: skip
    t, b = run({10: 0.045, 11: 0.020}, {10: "crypto_core", 11: "crypto_core"}, inp, cfg)
    assert t[10] == pytest.approx(0.045) and t[11] == pytest.approx(0.020) and b == []


def test_core_exemption_switches_off(cfg):
    c2 = cfg.model_copy(update={"constraints": cfg.constraints.model_copy(
        update={"protected_exempt_liquidity": False, "protected_exempt_redundancy": False})})
    inp = make_input(
        cands({10: {"asset_class": "crypto", "ticker": "BTC/USD", "adv_usd": 200.0},
               11: {"asset_class": "crypto", "ticker": "ETH/USD", "c": 0.6}}),
        returns=returns_frame(),
    )  # fmt: skip
    t, b = run({10: 0.045, 11: 0.020}, {10: "crypto_core", 11: "crypto_core"}, inp, c2)
    assert t[10] == pytest.approx(0.005) and t[11] == 0.0
    assert {(10, Reason.BLOCK_LIQUIDITY), (11, Reason.BLOCK_REDUNDANT)} == set(codes(b))


# ---- 5. earnings blackout --------------------------------------------------------------------
def test_earnings_blackout_new_standards_and_satellites_only(cfg):
    inp = make_input(
        cands({
            1: {"earn_sessions_next": 3.0, "sector": "A"},
            2: {"earn_sessions_next": 4.0, "sector": "B"},
            3: {"earn_sessions_next": 1.0, "sector": "C"},
            4: {"earn_sessions_next": 1.0, "sector": "D"},
            5: {"earn_sessions_next": 2.0, "sector": "E"},
        }),
        {4: held(4, "standards", 5.0)},
    )  # fmt: skip
    tiers = {1: "standards", 2: "standards", 3: "leaders", 4: "standards", 5: "satellites"}
    t, b = run({1: 0.04, 2: 0.04, 3: 0.04, 4: 0.04, 5: 0.04}, tiers, inp, cfg)
    # 1: 3 <= 3 rejected; 2: 4 passes; 3: leaders exempt; 4: already held; 5: 2 <= 3 rejected
    assert (t[1], t[5]) == (0.0, 0.0)
    assert (t[2], t[3], t[4]) == (0.04, 0.04, 0.04)
    assert codes(b) == [(1, Reason.BLOCK_EARNINGS), (5, Reason.BLOCK_EARNINGS)]


def test_inputs_not_mutated(cfg):
    inp = make_input(cands({1: {}}))
    targets = pd.Series({1: 0.10})
    apply_constraints(targets, pd.Series({1: "standards"}), inp, cfg)
    assert targets[1] == 0.10


# ---- min trade -------------------------------------------------------------------------------
def test_min_trade_drops_small_keeps_full_exit(cfg):
    delta = pd.Series({1: 0.002, 2: 0.0025, 3: -0.001, 4: -0.002, 5: 0.0})
    targets = pd.Series({1: 0.05, 2: 0.05, 3: 0.05, 4: 0.0, 5: 0.05})
    d, b = min_trade(delta, targets, cfg)
    # 0.002 and -0.001 are below 0.0025 -> zeroed; 0.0025 is not below; the -0.002 full exit stays
    assert d.to_dict() == {1: 0.0, 2: 0.0025, 3: 0.0, 4: -0.002, 5: 0.0}
    assert codes(b) == [(1, Reason.BLOCK_MIN_TRADE), (3, Reason.BLOCK_MIN_TRADE)]
    assert delta[1] == 0.002  # input untouched


# ---- switching hurdle ------------------------------------------------------------------------
def test_switching_free_slot_takes_highest_c(cfg):
    new = pd.Series({7: 0.65, 8: 0.90, 9: 0.70})
    held_c = pd.Series({1: 0.8, 2: 0.7})
    entries, swaps = switching_hurdle(new, held_c, 3, cfg)
    # one free slot: highest c (id 8); no replacement while slots remain
    assert entries == [8] and swaps == []


def test_switching_full_tier_exactly_at_hurdle_passes_below_fails(cfg):
    held_c = pd.Series({1: 0.486, 2: 0.490, 3: 0.495})
    # 0.494 - 0.486 = 0.008 >= 0.008 -> replaces the worst holding (id 1)
    assert switching_hurdle(pd.Series({7: 0.494}), held_c, 3, cfg) == ([], [(7, 1)])
    # 0.493 - 0.486 = 0.007 < 0.008 -> no switch
    assert switching_hurdle(pd.Series({7: 0.493}), held_c, 3, cfg) == ([], [])


def test_switching_repeats_while_hurdle_holds(cfg):
    held_c = pd.Series({1: 0.50, 2: 0.60, 3: 0.95})
    new = pd.Series({7: 0.90, 8: 0.85, 9: 0.65})
    # 0.90 vs 0.50 ok; 0.85 vs 0.60 ok (0.25); 0.65 vs 0.95 fails -> two swaps
    assert switching_hurdle(new, held_c, 3, cfg) == ([], [(7, 1), (8, 2)])


# ---- hysteresis ------------------------------------------------------------------------------
def test_hysteresis_needs_low_c_on_configured_runs(cfg):
    bar = cfg.constraints.hysteresis_exit_c
    lo = round(bar - 0.01, 4)
    c = pd.Series({1: lo, 2: lo, 3: round(bar + 0.05, 4), 4: bar, 5: round(bar - 0.10, 4)})
    runs = pd.Series({1: 1, 2: 0, 3: 5, 4: 9, 5: 1})
    keep = hysteresis_keep(c, runs, cfg)
    # 1: c<bar on 1 run -> out (hysteresis_exit_runs=1); 2: 0 runs -> kept; 3: c above -> kept;
    # 4: c == bar is not below -> kept; 5: c<bar on 1 run -> out
    assert keep.to_dict() == {1: False, 2: True, 3: True, 4: True, 5: False}
